import argparse
import os
import random
import sys
import time
import traceback

from pacman import readCommand, runGames
from searchAgents import SearchAgent


ALGORITHMS = {
    "dfs": {
        "fn": "depthFirstSearch",
        "prob": "FoodSearchProblem",
        "heuristic": "nullHeuristic",
    },
    "bfs": {
        "fn": "breadthFirstSearch",
        "prob": "FoodSearchProblem",
        "heuristic": "nullHeuristic",
    },
    "ucs": {
        "fn": "uniformCostSearch",
        "prob": "FoodSearchProblem",
        "heuristic": "nullHeuristic",
    },
    "astar": {
        "fn": "aStarSearch",
        "prob": "FoodSearchProblem",
        "heuristic": "foodHeuristic",
    },
}


class TrackedSearchAgent(SearchAgent):
    """SearchAgent mo rong de ghi lai so trang thai mo (_expanded), do dai duong di va thoi gian."""

    def __init__(self, fn="aStarSearch", prob="FoodSearchProblem", heuristic="foodHeuristic"):
        super().__init__(fn=fn, prob=prob, heuristic=heuristic)
        self.expanded = 0
        self.path_cost = 0
        self.elapsed_time = 0.0

    def registerInitialState(self, state):
        if self.searchFunction is None:
            raise Exception("No search function provided for SearchAgent")
        starttime = time.time()
        problem = self.searchType(state)
        self.actions = self.searchFunction(problem)
        if self.actions is None:
            self.actions = []
        self.elapsed_time = time.time() - starttime
        self.path_cost = problem.getCostOfActions(self.actions)
        self.expanded = getattr(problem, "_expanded", 0)
        print("Path found with total cost of %d in %.2f seconds" % (self.path_cost, self.elapsed_time))
        print("Search nodes expanded: %d" % self.expanded)


def make_map(name="prj1_30x30", size=30, seed=42, num_food=5):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("layouts", exist_ok=True)
    rng = random.Random(seed)

    grid = [[" "] * size for _ in range(size)]

    for i in range(size):
        grid[0][i] = "%"
        grid[size - 1][i] = "%"
        grid[i][0] = "%"
        grid[i][size - 1] = "%"

    for _ in range(500):
        ngang = rng.choice([True, False])
        do_dai = rng.randint(2, 5)
        r0 = rng.randint(2, size - 3)
        c0 = rng.randint(2, size - 3)

        o_moi = []
        hop_le = True
        for k in range(do_dai):
            if ngang:
                rr = r0
                cc = c0 + k
            else:
                rr = r0 + k
                cc = c0

            if rr < 2 or rr > size - 3 or cc < 2 or cc > size - 3:
                hop_le = False
                break

            if grid[rr][cc] != " ":
                hop_le = False
                break

            co_tuong_gan = False
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if grid[rr + dr][cc + dc] == "%":
                        co_tuong_gan = True
                        break
                if co_tuong_gan:
                    break

            if co_tuong_gan:
                hop_le = False
                break

            o_moi.append((rr, cc))

        if hop_le:
            for rr, cc in o_moi:
                grid[rr][cc] = "%"

    grid[1][1] = "P"
    grid[1][2] = " "
    grid[2][1] = " "

    o_trong = [
        (r, c)
        for r in range(1, size - 1)
        for c in range(1, size - 1)
        if grid[r][c] == " " and (r, c) != (1, 1)
    ]
    so_thuc_an = max(1, min(num_food, len(o_trong)))
    for fr, fc in rng.sample(o_trong, so_thuc_an):
        grid[fr][fc] = "."

    duong_dan = os.path.join("layouts", name + ".lay")
    with open(duong_dan, "w", encoding="utf-8") as f:
        for row in grid:
            f.write("".join(row) + "\n")

    return name


def lay_duong_di_thuc_te(games):
    if not games:
        return 0
    g = games[-1]
    if hasattr(g, "moveHistory") and g.moveHistory:
        buoc = sum(1 for idx, act in g.moveHistory if idx == 0 and act != "Stop")
        if buoc > 0:
            return buoc
    if hasattr(g, "stateHistory") and len(g.stateHistory) > 1:
        return len(g.stateHistory) - 1
    return 0


def chay_thuat_toan(ten_map, algo_key, quiet=False, zoom=0.65, frame_time=0.02):
    cfg = ALGORITHMS[algo_key]
    cmd = [
        "-p", "GoWestAgent",
        "-l", ten_map,
        "-k", "0",
        "-n", "1",
    ]
    if quiet:
        cmd.append("-q")
    else:
        cmd.extend(["-z", str(zoom), "--frameTime", str(frame_time)])

    args = readCommand(cmd)
    agent = TrackedSearchAgent(**cfg)
    args["pacman"] = agent

    print(f"\n>>> Dang chay thuat toan: {algo_key.upper()} (FoodSearchProblem)")
    games = runGames(**args)

    duong_di = lay_duong_di_thuc_te(games)
    if duong_di == 0 and agent.actions:
        duong_di = len(agent.actions)

    score = games[-1].state.getScore() if games else 0
    is_win = games[-1].state.isWin() if games else False

    return {
        "algo": algo_key,
        "fn": cfg["fn"],
        "heuristic": cfg["heuristic"],
        "path_len": duong_di,
        "expanded": agent.expanded,
        "time": agent.elapsed_time,
        "score": score,
        "win": is_win,
    }


def benchmark(ten_map, quiet=False, zoom=0.65, frame_time=0.02):
    """Benchmark toan bo cac thuat toan (dfs, bfs, ucs, astar) tren cung ban do."""
    results = []
    for algo_key in ALGORITHMS:
        res = chay_thuat_toan(
            ten_map,
            algo_key,
            quiet=quiet,
            zoom=zoom,
            frame_time=frame_time,
        )
        results.append(res)

    valid_paths = [r["path_len"] for r in results if r["path_len"] > 0]
    valid_expanded = [r["expanded"] for r in results if r["expanded"] > 0]

    ref_path = min(valid_paths) if valid_paths else 0
    min_expanded = min(valid_expanded) if valid_expanded else 0
    return results, ref_path, min_expanded


def in_bang_prj1(duong_di_thuc_te, trang_thai_thuc_te, ref_path, min_expanded, ten_thuat_toan=""):
    kq_toi_uu = (ref_path / duong_di_thuc_te * 100.0) if (ref_path and duong_di_thuc_te) else 0.0
    so_trang_thai = (min_expanded / trang_thai_thuc_te * 100.0) if (min_expanded and trang_thai_thuc_te) else 0.0

    tieu_de = f"CAC PHEP DO PROJECT 1 ({ten_thuat_toan.upper()})" if ten_thuat_toan else "CAC PHEP DO PROJECT 1"
    print(f"\n================ {tieu_de} ================")
    print(f"{'Chi tieu':<26} | {'Gia tri':<18}")
    print("-" * 47)
    print(f"{'Duong di Ref':<26} | {ref_path:<18}")
    print(f"{'Duong di thuc te':<26} | {duong_di_thuc_te:<18}")
    print(f"{'Ket qua toi uu (%)':<26} | {kq_toi_uu:<18.2f}")
    print(f"{'So trang thai toi thieu':<26} | {min_expanded:<18}")
    print(f"{'So trang thai thuc te':<26} | {trang_thai_thuc_te:<18}")
    print(f"{'So trang thai dc mo (%)':<26} | {so_trang_thai:<18.2f}")
    print("=" * 47)


def in_bang_tong_hop(results, ref_path, min_expanded):
    print("\n======================== BENCHMARK PROJECT 1 (FOOD SEARCH) ========================")
    print(
        f"{'Thuat toan':<10} | {'Duong di':<10} | {'Toi uu (%)':<11} | "
        f"{'Expanded':<10} | {'Mo (%)':<9} | {'Thoi gian (s)':<13}"
    )
    print("-" * 82)
    for r in results:
        kq_toi_uu = (ref_path / r["path_len"] * 100.0) if (ref_path and r["path_len"]) else 0.0
        so_trang_thai = (min_expanded / r["expanded"] * 100.0) if (min_expanded and r["expanded"]) else 0.0
        print(
            f"{r['algo'].upper():<10} | {r['path_len']:<10} | {kq_toi_uu:<11.2f} | "
            f"{r['expanded']:<10} | {so_trang_thai:<9.2f} | {r['time']:<13.3f}"
        )
    print("=" * 82)
    print(f"Ref path (toi uu): {ref_path} | Min expanded: {min_expanded}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark toan bo thuat toan Project 1 (DFS, BFS, UCS, A*) tren map 30x30."
    )
    parser.add_argument("--size", type=int, default=30, help="Kich thuoc ban do vuong (mac dinh: 30).")
    parser.add_argument("--seed", type=int, default=42, help="Seed sinh ban do (mac dinh: 42).")
    parser.add_argument("--num-food", type=int, default=5, help="So luong thuc an rai rac (mac dinh: 5).")
    parser.add_argument("-q", "--quiet", action="store_true", help="Tat do hoa de chay benchmark nhanh.")
    parser.add_argument("-z", "--zoom", type=float, default=0.65, help="Ti le phong to cua so do hoa.")
    parser.add_argument("--frame-time", type=float, default=0.02, help="Thoi gian tre giua cac khung hinh.")
    parser.add_argument("--no-pause", action="store_true", help="Khong doi nhan Enter khi ket thuc.")
    return parser.parse_args()


if __name__ == "__main__":
    cli = parse_args()

    try:
        ten_map = make_map(name="prj1_30x30", size=cli.size, seed=cli.seed, num_food=cli.num_food)
        results, ref_path, min_expanded = benchmark(
            ten_map,
            quiet=cli.quiet,
            zoom=cli.zoom,
            frame_time=cli.frame_time,
        )
#        for r in results:
#            in_bang_prj1(r["path_len"], r["expanded"], ref_path, min_expanded, ten_thuat_toan=r["algo"])
        in_bang_tong_hop(results, ref_path, min_expanded)
    except Exception:
        traceback.print_exc()

    if not cli.no_pause and sys.stdin.isatty():
        input("\nNhan Enter de thoat...")

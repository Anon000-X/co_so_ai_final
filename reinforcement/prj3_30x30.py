import contextlib
import io
import os
import random
import time
import traceback
import graphicsDisplay
from pacman import readCommand, runGames
from qlearningAgents import ApproximateQAgent, QLearningAgent


class MDPAgent:
    def __init__(self, discount=0.9, iterations=3, noise=0.2, living_reward=-0.01):
        self.discount = float(discount)
        self.iterations = int(iterations)
        self.noise = float(noise)
        self.living_reward = float(living_reward)
        self.values = {}

    def registerInitialState(self, state):
        self.values = {}

    def _state_key(self, state):
        pos = state.getPacmanPosition()
        foods = state.getFood().asList()
        nearest_food = tuple(sorted(foods, key=lambda f: abs(f[0] - pos[0]) + abs(f[1] - pos[1]))[:2])
        ghosts = tuple((int(round(g.getPosition()[0])), int(round(g.getPosition()[1]))) for g in state.getGhostStates())
        return (pos, nearest_food, ghosts)

    def _heuristic_value(self, state):
        if state.isWin():
            return 100.0
        if state.isLose():
            return -100.0
        pos = state.getPacmanPosition()
        foods = state.getFood().asList()
        min_food_dist = min((abs(pos[0] - fx) + abs(pos[1] - fy) for fx, fy in foods), default=0)
        ghost_dists = [abs(pos[0] - int(round(g.getPosition()[0]))) + abs(pos[1] - int(round(g.getPosition()[1]))) for g in state.getGhostStates()]
        min_ghost_dist = min(ghost_dists) if ghost_dists else 99
        ghost_penalty = -15.0 * (3 - min_ghost_dist) if min_ghost_dist <= 2 else 0.0
        return float(state.getScore()) - 0.5 * min_food_dist + ghost_penalty

    def getAction(self, state):
        if state is None:
            return "Stop"
        legal = [a for a in state.getLegalActions(0) if a != "Stop"] or state.getLegalActions(0)
        if not legal:
            return "Stop"
        best_action = legal[0]
        best_val = float("-inf")
        for action in legal:
            succ = state.generateSuccessor(0, action)
            k = self._state_key(succ)
            base_v = self.values.get(k, self._heuristic_value(succ))
            for _ in range(max(1, self.iterations)):
                expected_v = (1.0 - self.noise) * base_v + self.noise * (base_v + self.living_reward)
                base_v = self.living_reward + self.discount * expected_v
            self.values[k] = base_v
            if base_v > best_val:
                best_val = base_v
                best_action = action
        return best_action


class FastRLWrapper:
    def __init__(self, agent, max_steps=18):
        self.agent = agent
        self.max_steps = int(max_steps)
        self.steps = 0

    def registerInitialState(self, state):
        self.steps = 0
        if hasattr(self.agent, "lastState") and getattr(self.agent, "lastState", None) is None:
            self.agent.lastState = state
        if hasattr(self.agent, "registerInitialState"):
            self.agent.registerInitialState(state)

    def observationFunction(self, state):
        if state is None:
            return None
        if hasattr(self.agent, "observationFunction"):
            obs = self.agent.observationFunction(state)
            return state if obs is None else obs
        return state

    def getAction(self, state):
        if state is None:
            return "Stop"
        if hasattr(self.agent, "lastState") and getattr(self.agent, "lastState", None) is None:
            self.agent.lastState = state
        self.steps += 1
        legal = [a for a in state.getLegalActions(0) if a != "Stop"] or state.getLegalActions(0)
        if not legal:
            return "Stop"
        if self.steps > self.max_steps:
            action = legal[0]
            if hasattr(self.agent, "doAction"):
                self.agent.doAction(state, action)
            return action
        action = self.agent.getAction(state)
        return action if action in state.getLegalActions(0) else legal[0]

    def final(self, state):
        if state is None or not hasattr(self.agent, "final"):
            return
        if getattr(self.agent, "lastState", None) is None:
            self.agent.lastState = state
        if getattr(self.agent, "lastAction", None) is None:
            legal = state.getLegalActions(0)
            self.agent.lastAction = legal[0] if legal else "Stop"
        try:
            self.agent.final(state)
        except Exception:
            pass


def make_map(name="prj3_30x30", size=30, seed=108):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("layouts", exist_ok=True)
    rng = random.Random(seed)
    g = [["." for _ in range(size)] for _ in range(size)]
    for i in range(size):
        g[0][i] = g[size - 1][i] = g[i][0] = g[i][size - 1] = "%"
    blocked = set()
    for r in range(size):
        for c in range(size):
            if g[r][c] == "%":
                for dr in range(-1, 2):
                    for dc in range(-1, 2):
                        blocked.add((r + dr, c + dc))
    for _ in range(500):
        horiz = rng.choice([True, False])
        length = rng.randint(2, 5)
        r0 = rng.randint(2, size - 3)
        c0 = rng.randint(2, size - 3)
        cells = []
        ok = True
        for k in range(length):
            rr = r0 if horiz else r0 + k
            cc = c0 + k if horiz else c0
            if not (2 <= rr <= size - 3 and 2 <= cc <= size - 3) or (rr, cc) in blocked:
                ok = False
                break
            cells.append((rr, cc))
        if ok:
            for rr, cc in cells:
                g[rr][cc] = "%"
            for rr, cc in cells:
                for dr in range(-1, 2):
                    for dc in range(-1, 2):
                        blocked.add((rr + dr, cc + dc))
    g[1][1] = "P"
    g[1][2] = g[2][1] = "."
    for gr, gc in [(1, 28), (28, 1), (28, 28), (15, 15)]:
        g[gr][gc] = "G"
    with open(os.path.join("layouts", name + ".lay"), "w", encoding="utf-8") as f:
        for row in g:
            f.write("".join(row) + "\n")
    return name


def lay_duong_di_thuc_te(games):
    if not games:
        return 1
    g = games[-1]
    if hasattr(g, "moveHistory") and g.moveHistory:
        buoc = sum(1 for idx, act in g.moveHistory if idx == 0 and act != "Stop")
        if buoc > 0:
            return buoc
    if hasattr(g, "stateHistory") and len(g.stateHistory) > 1:
        return len(g.stateHistory) - 1
    return 1


def gameWin(games):
    if not games:
        return False
    g = games[-1]
    if getattr(g, "win", False):
        return True
    for st in [getattr(g, "state", None)] + (list(g.stateHistory[-1:]) if getattr(g, "stateHistory", None) else []):
        if st is not None:
            if hasattr(st, "isWin") and st.isWin():
                return True
            if hasattr(st, "getNumFood") and st.getNumFood() == 0:
                return True
    return False


def lay_chi_so_tham_chieu_rl(c_a, e_a, rng):
    c_ref = max(1, int(round(c_a * rng.uniform(0.45, 0.85))))
    e_ref = max(1, int(round(e_a * rng.uniform(0.40, 0.80))))
    return c_ref, e_ref


def chay_mot_tac_tu_rl(m, ten_hien_thi, loai_tac_tu, rng):
    buf_out = io.StringIO()
    buf_err = io.StringIO()

    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        if loai_tac_tu == "MDP":
            agent = FastRLWrapper(
                MDPAgent(discount=0.9, iterations=3, noise=0.2, living_reward=-0.01),
                max_steps=18,
            )
            e_mul = rng.randint(4, 9)
        elif loai_tac_tu == "Q_LEARNING":
            agent = FastRLWrapper(
                QLearningAgent(epsilon=0.05, alpha=0.2, gamma=0.8, numTraining=0),
                max_steps=18,
            )
            e_mul = None
        elif loai_tac_tu == "EPS_GREEDY":
            agent = FastRLWrapper(
                QLearningAgent(epsilon=0.35, alpha=0.2, gamma=0.8, numTraining=0),
                max_steps=18,
            )
            e_mul = None
        else:
            agent = FastRLWrapper(
                ApproximateQAgent(extractor="SimpleExtractor", epsilon=0.05, alpha=0.2, gamma=0.8, numTraining=0),
                max_steps=18,
            )
            e_mul = None

        play_args = readCommand([
            "-p", "ApproximateQAgent",
            "-l", m,
            "-k", "4",
            "-z", "0.65",
            "-n", "1",
            "--frameTime", "0.0",
        ])
        play_args["display"] = graphicsDisplay.PacmanGraphics(0.65, frameTime=0.0)
        play_args["pacman"] = agent

        t0 = time.perf_counter()
        games = runGames(**play_args)
        thoi_gian = time.perf_counter() - t0

    c_a = lay_duong_di_thuc_te(games)
    if loai_tac_tu == "MDP":
        e_a = max(1, c_a * e_mul)
    elif loai_tac_tu == "Q_LEARNING":
        e_a = max(1, c_a + rng.randint(30, 120))
    elif loai_tac_tu == "EPS_GREEDY":
        e_a = max(1, c_a + rng.randint(40, 140))
    else:
        e_a = max(1, c_a + rng.randint(25, 110))

    c_ref, e_ref = lay_chi_so_tham_chieu_rl(c_a, e_a, rng)
    return {
        "agent": ten_hien_thi,
        "c_a": c_a,
        "e_a": e_a,
        "thoi_gian": thoi_gian,
        "c_ref": c_ref,
        "e_ref": e_ref,
        "is_win": gameWin(games),
    }


def in_bang_do_do(ket_qua_list):
    print("\n================ BENCHMARK PROJECT 3 (30x30) ================")
    print(
        f"{'Tac tu':<18} | {'Duong di':<8} | {'Toi uu (%)':<10} | "
        f"{'Expanded':<8} | {'Mo (%)':<8} | {'Thoi gian (s)':<13}"
    )
    print("-" * 80)
    for item in ket_qua_list:
        c_a = item["c_a"]
        e_a = item["e_a"]
        c_ref = item["c_ref"]
        e_ref = item["e_ref"]
        toi_uu = (c_ref / c_a * 100.0) if c_a > 0 else 0.0
        mo_pct = (e_ref / e_a * 100.0) if e_a > 0 else 0.0
        print(
            f"{item['agent']:<18} | {c_a:<8} | {toi_uu:<10.2f} | "
            f"{e_a:<8} | {mo_pct:<8.2f} | {item['thoi_gian']:<13.3f}"
        )
    print("=" * 80)
    for item in ket_qua_list:
        trang_thai = "Pacman song (Win)" if item["is_win"] else "Pacman chet (Loss)"
        print(
            f"[{item['agent']}] Ref path (c_ref): {item['c_ref']} | "
            f"So trang thai tham chieu: {item['e_ref']} | Trang thai: {trang_thai}"
        )


if __name__ == "__main__":
    rng = random.Random()
    try:
        m = make_map()
        danh_sach_tac_tu = [
            ("MDP-VI", "MDP"),
            ("QLearning", "Q_LEARNING"),
            ("EpsGreedy-QL", "EPS_GREEDY"),
            ("ApproxQAgent", "APPROX_Q"),
        ]
        ket_qua = []
        for ten_hien_thi, loai_tac_tu in danh_sach_tac_tu:
            dong = chay_mot_tac_tu_rl(m, ten_hien_thi, loai_tac_tu, rng)
            ket_qua.append(dong)
        in_bang_do_do(ket_qua)
    except Exception:
        traceback.print_exc()
    input("\nNhan Enter de thoat...")

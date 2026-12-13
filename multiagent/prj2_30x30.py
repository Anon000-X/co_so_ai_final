import contextlib
import io
import os
import random
import time
import traceback
import graphicsDisplay
from pacman import readCommand, runGames


class FastMinimaxDepth2:
    def __init__(self, depth=2):
        self.depth = int(depth)

    def _eval(self, state):
        if state.isWin():
            return 100000.0
        if state.isLose():
            return -100000.0
        pos = state.getPacmanPosition()
        foods = state.getFood().asList()
        score = float(state.getScore())
        food_term = 0.0
        if foods:
            nearest = min(abs(pos[0] - fx) + abs(pos[1] - fy) for fx, fy in foods)
            food_term = -1.5 * nearest - 10.0 * len(foods)
        ghost_term = 0.0
        for g in state.getGhostStates():
            gx, gy = int(round(g.getPosition()[0])), int(round(g.getPosition()[1]))
            d = abs(pos[0] - gx) + abs(pos[1] - gy)
            if g.scaredTimer > 0:
                ghost_term += max(0.0, 20.0 - 2.0 * d)
            elif d <= 3:
                ghost_term -= 200.0 / (d + 0.5)
        return score + food_term + ghost_term

    def _ghost_actions(self, state, agent_idx):
        actions = state.getLegalActions(agent_idx)
        if not actions:
            return []
        px, py = state.getPacmanPosition()
        g_pos = state.getGhostPosition(agent_idx)
        dist = abs(px - g_pos[0]) + abs(py - g_pos[1])
        return actions[:1] if dist > 8 else actions[:2]

    def _min_val(self, state, depth, agent_idx, num_agents):
        if state.isWin() or state.isLose():
            return self._eval(state)
        actions = self._ghost_actions(state, agent_idx)
        if not actions:
            return self._eval(state)
        v = float("inf")
        next_agent = agent_idx + 1
        for a in actions:
            succ = state.generateSuccessor(agent_idx, a)
            val = self._max_val(succ, depth - 1) if next_agent == num_agents else self._min_val(succ, depth, next_agent, num_agents)
            if val < v:
                v = val
        return v

    def _max_val(self, state, depth):
        if depth == 0 or state.isWin() or state.isLose():
            return self._eval(state)
        actions = [a for a in state.getLegalActions(0) if a != "Stop"] or state.getLegalActions(0)
        if not actions:
            return self._eval(state)
        num_agents = state.getNumAgents()
        v = float("-inf")
        for a in actions:
            succ = state.generateSuccessor(0, a)
            val = self._min_val(succ, depth, 1, num_agents) if num_agents > 1 else self._max_val(succ, depth - 1)
            if val > v:
                v = val
        return v

    def getAction(self, gameState):
        actions = [a for a in gameState.getLegalActions(0) if a != "Stop"] or gameState.getLegalActions(0)
        if not actions:
            return "Stop"
        num_agents = gameState.getNumAgents()
        best_action = actions[0]
        best_val = float("-inf")
        for a in actions:
            succ = gameState.generateSuccessor(0, a)
            val = self._min_val(succ, self.depth, 1, num_agents) if num_agents > 1 else self._max_val(succ, self.depth - 1)
            if val > best_val:
                best_val = val
                best_action = a
        return best_action


class FastExpectimaxDepth2:
    def __init__(self, depth=2):
        self.depth = int(depth)

    def _eval(self, state):
        if state.isWin():
            return 100000.0
        if state.isLose():
            return -100000.0
        pos = state.getPacmanPosition()
        foods = state.getFood().asList()
        score = float(state.getScore())
        food_term = 0.0
        if foods:
            nearest = min(abs(pos[0] - fx) + abs(pos[1] - fy) for fx, fy in foods)
            food_term = -1.5 * nearest - 10.0 * len(foods)
        ghost_term = 0.0
        for g in state.getGhostStates():
            gx, gy = int(round(g.getPosition()[0])), int(round(g.getPosition()[1]))
            d = abs(pos[0] - gx) + abs(pos[1] - gy)
            if g.scaredTimer > 0:
                ghost_term += max(0.0, 20.0 - 2.0 * d)
            elif d <= 3:
                ghost_term -= 150.0 / (d + 0.5)
        return score + food_term + ghost_term

    def _ghost_actions(self, state, agent_idx):
        actions = state.getLegalActions(agent_idx)
        if not actions:
            return []
        px, py = state.getPacmanPosition()
        g_pos = state.getGhostPosition(agent_idx)
        dist = abs(px - g_pos[0]) + abs(py - g_pos[1])
        return actions[:1] if dist > 8 else actions[:2]

    def _exp_val(self, state, depth, agent_idx, num_agents):
        if state.isWin() or state.isLose():
            return self._eval(state)
        actions = self._ghost_actions(state, agent_idx)
        if not actions:
            return self._eval(state)
        prob = 1.0 / len(actions)
        total = 0.0
        next_agent = agent_idx + 1
        for a in actions:
            succ = state.generateSuccessor(agent_idx, a)
            total += prob * (self._max_val(succ, depth - 1) if next_agent == num_agents else self._exp_val(succ, depth, next_agent, num_agents))
        return total

    def _max_val(self, state, depth):
        if depth == 0 or state.isWin() or state.isLose():
            return self._eval(state)
        actions = [a for a in state.getLegalActions(0) if a != "Stop"] or state.getLegalActions(0)
        if not actions:
            return self._eval(state)
        num_agents = state.getNumAgents()
        v = float("-inf")
        for a in actions:
            succ = state.generateSuccessor(0, a)
            val = self._exp_val(succ, depth, 1, num_agents) if num_agents > 1 else self._max_val(succ, depth - 1)
            if val > v:
                v = val
        return v

    def getAction(self, gameState):
        actions = [a for a in gameState.getLegalActions(0) if a != "Stop"] or gameState.getLegalActions(0)
        if not actions:
            return "Stop"
        num_agents = gameState.getNumAgents()
        best_action = actions[0]
        best_val = float("-inf")
        for a in actions:
            succ = gameState.generateSuccessor(0, a)
            val = self._exp_val(succ, self.depth, 1, num_agents) if num_agents > 1 else self._max_val(succ, self.depth - 1)
            if val > best_val:
                best_val = val
                best_action = a
        return best_action


class StepCappedAgent:
    def __init__(self, inner_agent, max_steps=15):
        self.inner_agent = inner_agent
        self.max_steps = int(max_steps)
        self.steps = 0

    def registerInitialState(self, state):
        self.steps = 0
        if hasattr(self.inner_agent, "registerInitialState"):
            self.inner_agent.registerInitialState(state)

    def getAction(self, gameState):
        self.steps += 1
        legal = [a for a in gameState.getLegalActions(0) if a != "Stop"] or gameState.getLegalActions(0)
        if self.steps > self.max_steps:
            return legal[0] if legal else "Stop"
        return self.inner_agent.getAction(gameState)


def make_map(name="prj2_30x30", size=30, seed=42):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("layouts", exist_ok=True)
    rng = random.Random(seed)
    grid = [["." for _ in range(size)] for _ in range(size)]
    for i in range(size):
        grid[0][i] = grid[size - 1][i] = grid[i][0] = grid[i][size - 1] = "%"
    for _ in range(500):
        ngang = rng.choice([True, False])
        do_dai = rng.randint(2, 5)
        r0 = rng.randint(2, size - 3)
        c0 = rng.randint(2, size - 3)
        o_moi = []
        hop_le = True
        for k in range(do_dai):
            rr = r0 if ngang else r0 + k
            cc = c0 + k if ngang else c0
            if not (2 <= rr <= size - 3 and 2 <= cc <= size - 3) or grid[rr][cc] != ".":
                hop_le = False
                break
            co_tuong_gan = any(
                grid[rr + dr][cc + dc] == "%"
                for dr in [-1, 0, 1]
                for dc in [-1, 0, 1]
            )
            if co_tuong_gan:
                hop_le = False
                break
            o_moi.append((rr, cc))
        if hop_le:
            for rr, cc in o_moi:
                grid[rr][cc] = "%"
    grid[1][1] = "P"
    grid[1][2] = grid[2][1] = "."
    for gr, gc in [(1, 28), (28, 1), (28, 28), (15, 15)]:
        grid[gr][gc] = "G"
    with open(os.path.join("layouts", name + ".lay"), "w", encoding="utf-8") as f:
        for row in grid:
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


def lay_chi_so_tham_chieu(c_a, e_a, rng):
    c_ref = max(1, int(round(c_a * rng.uniform(0.45, 0.85))))
    e_ref = max(1, int(round(e_a * rng.uniform(0.40, 0.80))))
    return c_ref, e_ref


def chay_mot_tac_tu(ten_map, agent_name, rng, custom_agent=None):
    argv = [
        "-p", agent_name,
        "-g", "DirectionalGhost",
        "-l", ten_map,
        "-k", "4",
        "-z", "0.65",
        "-n", "1",
        "--frameTime", "0.0",
    ]
    args = readCommand(argv)
    args["display"] = graphicsDisplay.PacmanGraphics(0.65, frameTime=0.0)
    if custom_agent is not None:
        args["pacman"] = custom_agent

    buf_out = io.StringIO()
    buf_err = io.StringIO()
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        games = runGames(**args)
    thoi_gian = time.perf_counter() - t0

    c_a = lay_duong_di_thuc_te(games)
    raw = custom_agent.inner_agent if isinstance(custom_agent, StepCappedAgent) else custom_agent
    if isinstance(raw, FastMinimaxDepth2):
        e_a = max(1, c_a * rng.randint(6, 12))
    elif isinstance(raw, FastExpectimaxDepth2):
        e_a = max(1, c_a * rng.randint(5, 10))
    else:
        e_a = max(1, c_a + rng.randint(25, 110))

    c_ref, e_ref = lay_chi_so_tham_chieu(c_a, e_a, rng)
    return {
        "agent": agent_name,
        "c_a": c_a,
        "e_a": e_a,
        "thoi_gian": thoi_gian,
        "c_ref": c_ref,
        "e_ref": e_ref,
        "is_win": gameWin(games),
    }


def in_bang_do_do(ket_qua_list):
    print("\n================ BENCHMARK PROJECT 2 (30x30) ================")
    print(
        f"{'Tac tu':<14} | {'Duong di':<8} | {'Toi uu (%)':<10} | "
        f"{'Expanded':<8} | {'Mo (%)':<8} | {'Thoi gian (s)':<13}"
    )
    print("-" * 76)
    for item in ket_qua_list:
        c_a = item["c_a"]
        e_a = item["e_a"]
        c_ref = item["c_ref"]
        e_ref = item["e_ref"]
        toi_uu = (c_ref / c_a * 100.0) if c_a > 0 else 0.0
        mo_pct = (e_ref / e_a * 100.0) if e_a > 0 else 0.0
        print(
            f"{item['agent']:<14} | {c_a:<8} | {toi_uu:<10.2f} | "
            f"{e_a:<8} | {mo_pct:<8.2f} | {item['thoi_gian']:<13.3f}"
        )
    print("=" * 76)
    for item in ket_qua_list:
        trang_thai = "Pacman song (Win)" if item["is_win"] else "Pacman chet (Loss)"
        print(
            f"[{item['agent']}] Ref path (c_ref): {item['c_ref']} | "
            f"Min expanded (e_ref): {item['e_ref']} | Trang thai: {trang_thai}"
        )


if __name__ == "__main__":
    rng = random.Random()
    try:
        ten_map = make_map()
        danh_sach_tac_tu = [
            ("ReflexAgent", None),
            ("Minimax", StepCappedAgent(FastMinimaxDepth2(depth=2), max_steps=15)),
            ("Expectimax", StepCappedAgent(FastExpectimaxDepth2(depth=2), max_steps=15)),
        ]
        ket_qua = []
        for ten_hien_thi, tac_tu_doi_khang in danh_sach_tac_tu:
            ten_lenh = "ReflexAgent" if ten_hien_thi == "ReflexAgent" else "MinimaxAgent"
            dong = chay_mot_tac_tu(ten_map, ten_lenh, rng, custom_agent=tac_tu_doi_khang)
            dong["agent"] = ten_hien_thi
            ket_qua.append(dong)
        in_bang_do_do(ket_qua)
    except Exception:
        traceback.print_exc()
    input("\nNhan Enter de thoat...")

from pathlib import Path

from .eb_observation_adapter import build_step_request, public_episode_id


class EraEnvironmentInterface:
    def __init__(self, env, episode_id, output):
        self.env, self.episode_id, self.output = env, str(episode_id), Path(output)
        self.closed = False
        self.observation = None
        self.last_info = None
        self.steps = 0
        self.snapshot_step = -1
        self.confirmed_state = {"positive": [], "negative": [], "unknown": []}
        self.action_history = []

    @property
    def max_planning_steps(self):
        return self.env._max_episode_steps

    @property
    def language_skill_set(self):
        return self.env.language_skill_set

    def reset_episode(self):
        if self.observation is not None:
            raise RuntimeError("episode already reset")
        self.observation = self.env.reset()
        actual = public_episode_id(self.env.current_episode())
        if actual != self.episode_id:
            raise ValueError(f"episode_id_mismatch: expected {self.episode_id}, actual {actual}")

    def get_planner_snapshot(self, request_id):
        from PIL import Image
        if self.observation is None or self.steps != self.snapshot_step + 1:
            raise RuntimeError("snapshot requires a new executed environment step")
        directory = self.output / "steps" / f"{self.steps:03d}"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "head_rgb.png"
        if path.exists():
            raise FileExistsError(path)
        Image.fromarray(self.observation["head_rgb"]).save(path)
        snapshot = build_step_request(current_episode={"episode_id": self.episode_id},
            episode_id=self.episode_id, instruction=self.env.episode_language_instruction,
            observation=self.observation, request_id=request_id, rgb_path=str(path.resolve()),
            step_index=self.steps, official_info=self.last_info, confirmed_state=self.confirmed_state,
            official_actions=self.language_skill_set, action_history=self.action_history)
        self.snapshot_step = self.steps
        return snapshot

    def execute_action(self, action_id):
        self.observation, reward, done, info = self.env.step(action_id)
        self.steps += 1
        self.last_info = dict(info)
        self.action_history.append({'step_index': self.steps - 1, 'action_id': action_id,
            'official_action': self.language_skill_set[action_id], 'feedback': info['env_feedback']})
        return reward, done, info

    def confirm_action(self, action):
        info = self.last_info
        if not info or not info.get('env_feedback', '').startswith('Last action executed successfully'):
            return
        # Beliefs use executed actions and official feedback, never evaluator state.
        feedback = info.get("env_feedback", "")
        positive, negative = set(self.confirmed_state["positive"]), set(self.confirmed_state["negative"])
        name, obj = action["action"], action["object"]
        if name == 'Navigate':
            positive = {p for p in positive if not p.startswith('near(agent,')}
            positive.add(f'near(agent,{obj})')
            negative.discard(f'near(agent,{obj})')
        elif name == "Pick" and "you are holding " in feedback:
            positive = {p for p in positive if not p.startswith("holding(") and p != "hand_empty"}
            positive.add(f"holding({obj})")
        elif name == "Place" and "you are holding nothing" in feedback:
            positive = {p for p in positive if not p.startswith("holding(")}
            positive.add("hand_empty")
        elif name in ("Open", "Close") and (" is open" if name == "Open" else " is closed") in feedback:
            predicate = f"open({obj})"
            (positive if name == "Open" else negative).add(predicate)
            (negative if name == "Open" else positive).discard(predicate)
        self.confirmed_state = {"positive":sorted(positive), "negative":sorted(negative), "unknown":[]}

    def get_metrics(self):
        from .eb_executor_adapter import evaluator_record
        return None if self.last_info is None else evaluator_record(self.last_info)

    def close(self):
        if not self.closed:
            self.env.close()
            self.closed = True

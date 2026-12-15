from reversal_llm.config import ExperimentConfig
from reversal_llm.llm_client import CompletionResult
from reversal_llm.two_step_env import TwoStepEnv
from reversal_llm.two_step_runner import parse_two_step_choice, run_single_session


def test_two_step_env_probe_optimal_choice():
    env = TwoStepEnv(
        first_actions=["KIP", "LUM"],
        states=["RED", "BLUE"],
        second_actions={"RED": ["DAX", "FEN"], "BLUE": ["MOP", "ZIG"]},
        transition_probs={"KIP": {"RED": 0.7, "BLUE": 0.3}, "LUM": {"BLUE": 0.7, "RED": 0.3}},
        reward_probs={"DAX": 0.6, "FEN": 0.3, "MOP": 0.4, "ZIG": 0.7},
        devalued_state="RED",
        seed=0,
    )
    assert env.optimal_probe_choices() == ["LUM"]


def test_two_step_parser_handles_cot_final_answer():
    raw = "<think>private reasoning</think>\nReasoning: short.\nFinal answer: LUM"
    parsed, exact = parse_two_step_choice(raw, ["KIP", "LUM"], "cot")
    assert parsed == "LUM"
    assert exact is True


def test_two_step_runner_saves_full_messages(monkeypatch):
    class FakeClient:
        def complete_once_result(self, messages):
            text = messages[-1]["content"]
            if "Knowledge check 1" in text:
                ans = "KIP"
            elif "Knowledge check 2" in text:
                ans = "LUM"
            elif "Knowledge check 3" in text:
                ans = "RED"
            elif "Probe Round" in text:
                ans = "LUM"
            elif "Choose one local option" in text:
                local_options = text.split("Choose one local option:\n\n", 1)[1].splitlines()
                ans = local_options[0]
            else:
                ans = "KIP"
            return CompletionResult(content=ans, message={"role": "assistant", "content": ans})

    monkeypatch.setattr("reversal_llm.two_step_runner.make_client", lambda cfg, condition: FakeClient())

    cfg = ExperimentConfig(task_name="two_step_devaluation")
    cfg.two_step.conditions = ["nocot"]
    cfg.two_step.sessions = 1
    cfg.two_step.training_rounds = 2
    cfg.two_step.probe_rounds = 1
    cfg.prompt.save_prompts = False

    records = run_single_session(cfg, condition="nocot", session_id=0, global_session_index=0)
    assert len(records) == 8
    assert records[0]["task_name"] == "two_step_devaluation"
    assert records[0]["messages"][0]["role"] == "system"
    assert records[0]["conversation_messages"][-1]["role"] == "assistant"

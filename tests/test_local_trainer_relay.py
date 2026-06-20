import json
import threading
import urllib.request

import pytest
from raw_state_factory import make_raw_state

from survival_game_learning_environment.local_trainer_relay import LocalTrainerRelay, RelayGameSession


def post(port, agent, observation):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/exchange",
        data=json.dumps({"agent": agent, "observation": observation}).encode(),
        headers={"Content-Type": "application/json", "Origin": "https://game.example"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.loads(response.read()), response.headers


@pytest.fixture
def relay():
    server = LocalTrainerRelay(port=8799, action_wait_seconds=0.3)
    server.start()
    yield server
    server.stop()


def page_thread(port, agent, observations, replies):
    def run():
        for observation in observations:
            replies.append(post(port, agent, observation)[0])

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def test_page_without_trainer_gets_an_idle_action(relay):
    reply, headers = post(relay.port, "agent-1", make_raw_state())
    assert reply["waiting"] is True
    assert reply["action"]["turn"] == 0.0
    assert headers["Access-Control-Allow-Origin"] == "https://game.example"
    assert headers["Access-Control-Allow-Private-Network"] == "true"


def test_bad_request_is_refused(relay):
    request = urllib.request.Request(
        f"http://127.0.0.1:{relay.port}/exchange", data=b"{}", method="POST"
    )
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(request, timeout=5)
    assert error.value.code == 400


def test_start_episode_waits_for_a_playable_run(relay):
    session = RelayGameSession(relay, "agent-1", observation_wait_seconds=5)
    replies = []
    dead = make_raw_state(self__alive=0)
    no_control = make_raw_state(inputEnabled=False)
    alive = make_raw_state(tick=7)
    thread = page_thread(relay.port, "agent-1", [dead, no_control, alive], replies)
    assert session.start_episode()["tick"] == 7
    thread.join(timeout=5)


def test_step_sends_the_action_and_returns_the_next_observation(relay):
    session = RelayGameSession(relay, "agent-1", observation_wait_seconds=5)
    replies = []
    thread = page_thread(relay.port, "agent-1", [make_raw_state(tick=1)], replies)
    assert session.start_episode()["tick"] == 1
    thread.join(timeout=5)

    def later_page():
        replies.append(post(relay.port, "agent-1", make_raw_state(tick=2))[0])
        replies.append(post(relay.port, "agent-1", make_raw_state(tick=3))[0])

    page = threading.Thread(target=later_page, daemon=True)
    page.start()
    observation = session.step({"forward": 1, "turn": 0.1}, 100)
    page.join(timeout=5)
    assert observation["tick"] in (2, 3)
    sent = [reply["action"] for reply in replies if reply["action"].get("forward") == 1]
    assert sent and sent[0]["milliseconds"] == 100


def test_two_agents_have_separate_channels(relay):
    first = RelayGameSession(relay, "agent-1", observation_wait_seconds=5)
    second = RelayGameSession(relay, "agent-2", observation_wait_seconds=5)
    replies = []
    threads = [
        page_thread(relay.port, "agent-1", [make_raw_state(tick=11)], replies),
        page_thread(relay.port, "agent-2", [make_raw_state(tick=22)], replies),
    ]
    assert first.start_episode()["tick"] == 11
    assert second.start_episode()["tick"] == 22
    for thread in threads:
        thread.join(timeout=5)
    assert relay.agent_names() == ["agent-1", "agent-2"]


def test_no_page_gives_a_clear_timeout(relay):
    session = RelayGameSession(relay, "agent-9", observation_wait_seconds=0.3)
    with pytest.raises(TimeoutError):
        session.start_episode()

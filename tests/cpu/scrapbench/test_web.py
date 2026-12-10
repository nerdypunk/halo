"""The ScrapBench web server: it starts games, passes moves to the game, saves a log per game and replays it."""

import pytest

flask = pytest.importorskip("flask")

from scrapbench.web.server import _serve, build_app  # noqa: E402


@pytest.fixture
def client(tmp_path):
    return build_app(tmp_path).test_client()


def _start(client, seed=0):
    response = client.post("/api/games", json={"seed": seed})
    assert response.status_code == 200
    return response.get_json()


def test_the_page_and_the_rules_are_served(client):
    assert b"ScrapBench" in client.get("/").data
    assert "tank needs" in client.get("/api/rules").get_json()["rules"]


def test_the_runs_page_is_drawn_from_the_saved_runs_and_linked_from_the_game_page(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    client = build_app(tmp_path, results).test_client()

    assert b'href="/runs"' in client.get("/").data
    assert b"No evaluations saved yet" in client.get("/runs").data


def test_a_new_game_starts_from_the_chosen_seed_and_is_saved(client, tmp_path):
    data = _start(client, seed=3)
    assert data["state"]["seed"] == 3 and data["state"]["turn"] == 1
    assert (tmp_path / data["log_file"]).exists()


@pytest.mark.parametrize("seed", [None, -1, "4", 1.5])
def test_a_bad_seed_is_refused(client, seed):
    response = client.post("/api/games", json={"seed": seed})
    assert response.status_code == 400 and "seed" in response.get_json()["error"]


def test_a_move_goes_through_the_game(client):
    game_id = _start(client)["id"]
    move = {"action": "sell", "trader": "mara", "item": "a3", "price": 24, "condition": "good"}
    data = client.post(f"/api/games/{game_id}/moves", json={"move": move}).get_json()
    assert data["turn"]["message"].startswith("Mara: Deal") and data["state"]["turn"] == 2
    assert data["turn"]["explanation"].startswith("You sold your broken armor to Mara")


def test_a_malformed_move_is_a_400_that_uses_no_turn(client):
    game_id = _start(client)["id"]
    response = client.post(f"/api/games/{game_id}/moves", json={"move": {"action": "buy", "trader": "mara"}})
    assert response.status_code == 400 and "not valid" in response.get_json()["error"]
    wait = client.post(f"/api/games/{game_id}/moves", json={"move": {"action": "wait"}}).get_json()
    assert wait["turn"]["turn"] == 1


def test_a_move_after_the_battle_is_refused(client):
    game_id = _start(client)["id"]
    for _ in range(15):
        client.post(f"/api/games/{game_id}/moves", json={"move": {"action": "wait"}})
    response = client.post(f"/api/games/{game_id}/moves", json={"move": {"action": "wait"}})
    assert response.status_code == 409


def test_a_game_continues_after_the_server_restarts(tmp_path):
    first = build_app(tmp_path).test_client()
    game_id = _start(first)["id"]
    first.post(f"/api/games/{game_id}/moves", json={"move": {"action": "wait"}})
    restarted = build_app(tmp_path).test_client()
    data = restarted.post(f"/api/games/{game_id}/moves", json={"move": {"action": "wait"}}).get_json()
    assert data["turn"]["turn"] == 2 and data["state"]["turns_used"] == 2
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_a_game_reopens_after_a_restart_where_it_left_off(tmp_path):
    first = build_app(tmp_path).test_client()
    game_id = _start(first, seed=4)["id"]
    first.post(f"/api/games/{game_id}/moves", json={"move": {"action": "wait"}})
    data = build_app(tmp_path).test_client().get(f"/api/games/{game_id}").get_json()
    assert data["id"] == game_id and data["state"]["seed"] == 4 and data["state"]["turn"] == 2
    assert data["state"]["history"][0]["explanation"].startswith("You waited")


@pytest.mark.parametrize("game_id", ["nope", "0123456789ab"])
def test_reopening_a_game_with_no_saved_log_is_a_404(client, game_id):
    assert client.get(f"/api/games/{game_id}").status_code == 404


def test_the_saved_games_list_says_which_can_continue(client):
    unfinished = _start(client)["id"]
    finished = _start(client, seed=1)["id"]
    for _ in range(15):
        client.post(f"/api/games/{finished}/moves", json={"move": {"action": "wait"}})
    listed = {log["id"]: log for log in client.get("/api/logs").get_json()["logs"]}
    assert listed[unfinished]["done"] is False and listed[finished]["done"] is True


def test_a_saved_game_whose_answers_changed_cannot_continue(tmp_path):
    first = build_app(tmp_path).test_client()
    game_id = _start(first)["id"]
    first.post(f"/api/games/{game_id}/moves", json={"move": {"action": "wait"}})
    (path,) = tmp_path.glob("*.json")
    path.write_text(path.read_text().replace("You wait.", "Something else."))
    response = build_app(tmp_path).test_client().post(f"/api/games/{game_id}/moves", json={"move": {"action": "wait"}})
    assert response.status_code == 409 and "rules changed" in response.get_json()["error"]


@pytest.mark.parametrize("game_id", ["nope", "0123456789ab", "*"])
def test_a_game_with_no_saved_log_is_a_404(client, game_id):
    response = client.post(f"/api/games/{game_id}/moves", json={"move": {"action": "wait"}})
    assert response.status_code == 404 and "no saved game" in response.get_json()["error"]


def test_a_saved_game_is_listed_and_replays_step_by_step(client):
    game_id = _start(client)["id"]
    client.post(f"/api/games/{game_id}/moves", json={"move": {"action": "wait"}})
    (listed,) = client.get("/api/logs").get_json()["logs"]
    assert listed["turns"] == 1 and listed["score"] is None
    steps = client.get(f"/api/logs/{listed['name']}").get_json()["steps"]
    assert [step["turns_used"] for step in steps] == [0, 1]


def test_only_listed_log_files_can_be_read(client):
    assert client.get("/api/logs/..%2F..%2Fetc%2Fpasswd").status_code == 404


@pytest.mark.parametrize(("lan", "ipv4_host"), [(False, "127.0.0.1"), (True, "0.0.0.0")])
def test_the_page_answers_other_devices_only_with_lan(tmp_path, lan, ipv4_host):
    servers = _serve(build_app(tmp_path), 0, lan)
    try:
        assert servers[0].server_address[0] == ipv4_host
        assert all(server.server_address[0] in {ipv4_host, "::1"} for server in servers)
    finally:
        for server in servers:
            server.server_close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

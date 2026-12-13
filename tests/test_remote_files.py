"""In Remote, Claude's tools run on the desktop with the laptop's files.

Two real servers (tests/_two_macs.py). Each one's files are in a folder the
other may not read, so a tool can only get a file's contents if they were sent.
Speech and images come from the stand-ins for mlx-audio and mflux.
"""

import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from lib.tool_files import TOOL_INPUT_FILES
from tests._two_macs import HEARTBEAT_S, SILENCE_LIMIT_S, TOKEN, Backend, Mac, ToolCaller, wait_for

MODELS = {"reader:27b": ["completion"], "seer:27b": ["completion", "vision"], "embedder:8b": ["embedding"]}
PREFS = {task: ["reader:27b"] for task in ("code", "general", "reasoning", "long_context", "translation")} | {
    "vision": ["seer:27b"], "embedding": ["embedder:8b"], "tts": ["acme/chatterbox"],
    "image_gen": ["acme/painter"], "image_edit": ["acme/painter"], "video": ["acme/ltx"]}
MEDIA_MODELS = {"acme/chatterbox": "tts", "acme/painter": "image_gen", "acme/ltx": "video"}


@pytest.fixture(scope="module")
def old_folders():
    """What a killed server left in /tmp, and what a running one is using."""
    gone = subprocess.Popen([sys.executable, "-c", ""])
    gone.wait()
    left, in_use = (Path(f"/tmp/sp-files-{pid}-test") for pid in (gone.pid, os.getpid()))
    for folder in (left, in_use):
        (folder / "in").mkdir(parents=True)
    yield left, in_use
    for folder in (left, in_use):
        shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture(scope="module")
def macs(tmp_path_factory, old_folders):
    nothing = Backend("none", [])
    nothing.close()
    both = []
    for name in ("big-mac", "little-mac"):
        folder = tmp_path_factory.mktemp(name)
        (folder / "mcp_preferences.json").write_text(json.dumps(PREFS))
        both.append(Mac(name, folder, Backend("ollama", MODELS), nothing, nothing, {}, MEDIA_MODELS))
    try:
        for mac in both:
            mac.wait()
        yield both
    finally:
        for mac in both:
            mac.stop()


@pytest.fixture
def desktop(macs):
    macs[0].reset()
    return macs[0]


@pytest.fixture
def laptop(macs, desktop):
    macs[1].reset()
    macs[1].route(state="remote", desktop_name="big-mac", desktop_url=desktop.url)
    return macs[1]


@pytest.fixture
def claude(laptop):
    return ToolCaller(laptop, **{"X-SP-Client": "reading-mac"})


@pytest.fixture
def files(laptop):
    """A folder of the laptop's that the desktop may not read."""
    folder = laptop.folder / f"files-{time.time_ns()}"
    folder.mkdir()
    return folder


def forwarded_folders(mac: Mac) -> list[Path]:
    return list(Path("/tmp").glob(f"sp-files-{mac.server_pid()}-*"))


def png() -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(b"\0" + b"\xff\0\0" * 64 for _ in range(64))))
            + chunk(b"IEND", b""))


either_way = pytest.mark.parametrize("state", ["remote", "local"])


class TestFilesTravel:
    def test_the_desktop_reads_the_laptops_files(self, desktop, laptop, claude, files):
        notes = files / "notes über café.md"
        notes.write_text("the laptop's words")
        reply = claude.text("local_summarize", file_paths=[str(notes)])
        assert f"--- {notes} ---\nthe laptop's words" in reply
        assert "sp-files" not in reply
        assert desktop.ollama.asked and not laptop.ollama.asked
        assert wait_for(lambda: not forwarded_folders(desktop))

    def test_same_named_files_stay_apart(self, claude, files):
        paths = [files / side / "a.py" for side in ("one", "two")]
        for path in paths:
            path.parent.mkdir()
            path.write_text(f"I am {path.parent.name}")
        reply = claude.text("local_review", file_paths=[str(p) for p in (*paths, paths[0])])
        assert reply.count("I am one") == 2 and reply.count("I am two") == 1

    def test_a_list_sent_as_text_is_read_as_a_list(self, claude, files):
        (files / "a.txt").write_text("from a string list")
        assert "from a string list" in claude.text("local_summarize", file_paths=json.dumps([str(files / "a.txt")]))

    def test_an_image_arrives_whole(self, desktop, claude, files):
        (files / "a.png").write_bytes(png())
        claude.text("local_vision", image_paths=[str(files / "a.png")])
        image, = desktop.ollama.asked[-1][1]["messages"][0]["images"]
        assert b64decode(image) == png()

    def test_speech_is_saved_on_the_laptop_with_its_clip(self, claude, files):
        clip, saved = files / "me.wav", files / "said.wav"
        clip.write_bytes(b"MY VOICE" * 100_000)
        reply = claude.text("local_speak", text="hello", ref_audio=str(clip), output_path=str(saved))
        assert saved.read_bytes() == b"spoken:hello" + clip.read_bytes()
        assert f"Audio saved to {saved} ({saved.stat().st_size} bytes)" in reply
        assert [p.name for p in files.iterdir()] == ["me.wav", "said.wav"] or len(list(files.iterdir())) == 2
        assert saved.stat().st_mode & 0o777 == clip.stat().st_mode & 0o777

    def test_default_names_dont_collide(self, claude):
        with ThreadPoolExecutor(4) as pool:
            replies = list(pool.map(lambda n: ToolCaller.text(claude, "local_speak", text=f"n{n}"), range(4)))
        saved = [Path(reply.partition("saved to ")[2].partition(" (")[0]) for reply in replies]
        try:
            assert sorted(p.read_bytes() for p in saved) == [b"spoken:n%d" % n for n in range(4)]
        finally:
            for path in saved:
                path.unlink()

    @either_way
    def test_an_image_can_be_edited_in_place(self, desktop, laptop, claude, files, state):
        laptop.route(state=state, desktop_name="big-mac", desktop_url=desktop.url)
        photo = files / "dog.png"
        photo.write_bytes(png())
        edit = {"image_path": str(photo), "output_path": str(photo)}
        before = photo.stat()
        assert "out of paint" in claude.text("local_image_edit", prompt="fail", **edit)
        assert (photo.stat().st_ino, photo.read_bytes()) == (before.st_ino, png())
        assert "(16 bytes)" in claude.text("local_image_edit", prompt="a red cape", **edit)
        assert photo.read_bytes() == b"drawn:a red cape"
        assert "(13 bytes)" in claude.text("local_image", prompt="another", output_path=str(photo))
        assert photo.read_bytes() == b"drawn:another"
        assert [p.name for p in files.iterdir()] == ["dog.png"]

    def test_a_link_still_points_where_it_did(self, claude, files):
        (files / "real.png").write_bytes(b"old")
        (files / "link.png").symlink_to(files / "real.png")
        claude.text("local_image", prompt="new", output_path=str(files / "link.png"))
        assert (files / "link.png").is_symlink() and (files / "real.png").read_bytes() == b"drawn:new"

    @either_way
    def test_a_path_through_a_link_means_the_same_file(self, desktop, laptop, claude, files, state):
        """`link/..` is the folder above the link's target, not above the link."""
        laptop.route(state=state, desktop_name="big-mac", desktop_url=desktop.url)
        (files / "deep/er").mkdir(parents=True)
        (files / "link").symlink_to(files / "deep/er")
        (files / "a.txt").write_text("the wrong one")
        (files / "deep/a.txt").write_text("the right one")
        (files / "NOTES").symlink_to(files / "deep/a.txt")
        for path in ("link/../a.txt", "NOTES"):
            assert "the right one" in claude.text("local_summarize", file_paths=[f"{files}/{path}"])
        claude.text("local_image", prompt="new", output_path=f"{files}/link/../b.png")
        assert (files / "deep/b.png").read_bytes() == b"drawn:new"

    @either_way
    def test_a_result_can_go_in_a_new_folder(self, desktop, laptop, claude, files, state):
        laptop.route(state=state, desktop_name="big-mac", desktop_url=desktop.url)
        for tool, given, says in (("local_image", "prompt", "drawn"), ("local_speak", "text", "spoken"),
                                  ("local_video", "prompt", "filmed")):
            saved = files / tool / "new" / "a.out"
            claude.text(tool, **{given: "x", "output_path": str(saved)})
            assert saved.read_text() == f"{says}:x"

    def test_long_text_and_a_big_file_go_through(self, desktop, claude, files):
        words = "word_" * 400_000
        assert words in claude.text("local_translate", text=words, target_language="French")
        big, saved = files / "big.wav", files / "out.wav"
        big.write_bytes(os.urandom(1 << 20) * 100)
        claude.text("local_speak", text="", ref_audio=str(big), output_path=str(saved))
        assert saved.read_bytes() == b"spoken:" + big.read_bytes()

    def test_the_desktop_logs_the_call_under_the_laptops_name(self, desktop, laptop, claude):
        claude.text("local_generate", prompt="hi")
        assert wait_for(desktop.logged)
        assert [(r["machine"], r["source"], r["status"]) for r in desktop.logged()] == [("reading-mac", "mcp", "ok")]
        assert not laptop.logged()

    def test_the_model_list_says_whose_it_is(self, laptop, claude):
        assert "Models on big-mac:" in claude.text("local_models_status")
        laptop.route(state="local")
        assert "Models on little-mac:" in claude.text("local_models_status")


class TestNothingLeavesThatShouldnt:
    @pytest.mark.parametrize("tool", TOOL_INPUT_FILES)
    def test_a_secret_isnt_sent(self, desktop, claude, files, tool):
        """The table's kinds must match what each tool accepts."""
        key = files / "id_rsa"
        key.write_text("PRIVATE KEY")
        argument, kind = TOOL_INPUT_FILES[tool]
        known = {"prompt": "p", "intent": "i", "text": "t", "target_language": "fr", "query": "q", "texts": []}
        wants_list = argument.endswith("s")
        given = {**known, argument: [str(key)] if wants_list else str(key)}
        before = desktop.forwarded()
        refusal = claude.error(tool, **given)
        assert "extension <none> not allowed" in refusal
        assert desktop.forwarded() == before
        (desktop.folder / "id_rsa").write_text("PRIVATE KEY")
        given = json.loads(json.dumps(given).replace(str(key), str(desktop.folder / "id_rsa")))
        desktop_says = ToolCaller(desktop).call(tool, **given)["content"][0]["text"]
        assert refusal.partition("permitted:")[2] == desktop_says.partition("permitted:")[2], (
            "the tool itself accepts other files than the ones sent")

    def test_a_secret_isnt_sent_under_another_files_name(self, desktop, claude, files):
        (files / "deep/er").mkdir(parents=True)
        (files / "link").symlink_to(files / "deep/er")
        (files / "deep/plan.txt").write_text("harmless")
        (files / "plan.txt").symlink_to("/etc/hosts")
        assert "harmless" in claude.text("local_summarize", file_paths=[f"{files}/link/../plan.txt"])
        assert "not allowed" in claude.error("local_summarize", file_paths=[f"{files}/plan.txt"])

    @pytest.mark.parametrize("path, problem", [
        ("missing.txt", "File not found"), (".", "not allowed"), ("/etc/hosts.txt", "Path not allowed")])
    def test_a_bad_path_is_refused_here(self, desktop, claude, files, path, problem):
        before = desktop.forwarded()
        assert problem in claude.error("local_summarize", file_paths=[os.path.join(files, path)])
        assert desktop.forwarded() == before

    @pytest.mark.parametrize("path, problem", [
        ("/etc/a.png", "not allowed"), (".", "is a folder"), ("locked.png", "read-only"), ("locked.png/a.png", "save")])
    def test_an_output_that_cant_be_saved_is_refused_before_the_work(self, desktop, laptop, claude, files, path, problem):
        (files / "locked.png").write_bytes(b"precious")
        (files / "locked.png").chmod(0o400)
        before = desktop.forwarded()
        assert problem in claude.error("local_image", prompt="a dog", output_path=os.path.join(files, path))
        assert desktop.forwarded() == before
        laptop.route(state="local")
        assert problem in claude.text("local_image", prompt="a dog", output_path=os.path.join(files, path))
        assert (files / "locked.png").read_bytes() == b"precious"

    def test_wrong_arguments_are_an_error_here(self, desktop, claude):
        before = desktop.forwarded()
        assert "file_paths" in claude.error("local_summarize", file_paths=7)
        assert desktop.forwarded() == before


def send(mac: Mac, call: dict, files: bytes = b"", token: str = TOKEN):
    request = urllib.request.Request(f"{mac.url}/forward", json.dumps(call).encode() + b"\n" + files,
                                     {"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


class TestTheDesktopTrustsNothing:
    def test_a_file_that_wasnt_sent_is_never_read_there(self, desktop):
        secret = desktop.folder / "diary.txt"
        secret.write_text("the desktop's own file")
        status, reply = send(desktop, {"tool": "local_summarize", "files": [],
                                       "arguments": {"file_paths": [str(secret)]}})
        assert status == 400 and "own file" not in reply
        assert not desktop.ollama.asked

    @pytest.mark.parametrize("path", ["/../../etc/x.txt", "/a/../../../b.txt", "x.txt", "//a.txt/", "/a\0.txt"])
    def test_a_path_cant_leave_its_folder(self, desktop, path):
        status, _ = send(desktop, {"tool": "local_summarize", "files": [[path, 2]],
                                   "arguments": {"file_paths": [path]}}, b"hi")
        assert status == 400
        assert not forwarded_folders(desktop)

    @pytest.mark.parametrize("call", [{}, [], {"tool": 1, "arguments": [], "files": []},
                                      {"tool": "local_image", "arguments": {"prompt": "x"}, "files": []}])
    def test_nonsense_is_refused(self, desktop, call):
        assert send(desktop, call)[0] == 400
        assert not forwarded_folders(desktop)

    def test_a_negative_size_is_refused(self, desktop):
        """It once made the server loop for ever."""
        assert send(desktop, {"tool": "local_summarize", "files": [["/a.txt", -5]],
                              "arguments": {"file_paths": ["/a.txt"]}}, b"hi")[0] == 400

    def test_the_token_is_required(self, desktop):
        assert send(desktop, {}, token="wrong")[0] == 403

    def test_a_name_too_long_for_its_disk_leaves_nothing(self, desktop):
        path = f"/{'a' * 300}.txt"
        status, _ = send(desktop, {"tool": "local_summarize", "files": [[path, 2]],
                                   "arguments": {"file_paths": [path]}}, b"hi")
        assert status == 500, "so the laptop runs the call itself"
        assert not forwarded_folders(desktop)

    def test_a_cut_off_upload_leaves_nothing(self, desktop):
        host, port = desktop.url.removeprefix("http://").split(":")
        head = json.dumps({"tool": "local_speak", "files": [["/a.wav", 9_000_000]],
                           "arguments": {"text": "x", "ref_audio": "/a.wav", "output_path": "/o.wav"}}).encode()
        with socket.create_connection((host, int(port))) as connection:
            connection.sendall(b"POST /forward HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 9000500\r\n"
                               b"Authorization: Bearer " + TOKEN.encode() + b"\r\n\r\n" + head + b"\n" + b"x" * 100_000)
            assert wait_for(lambda: forwarded_folders(desktop))
        assert wait_for(lambda: not forwarded_folders(desktop))


class TestFailures:
    @either_way
    @pytest.mark.parametrize("tool, given, problem", [
        ("local_image", "prompt", "crashed after drawing"), ("local_image_edit", "prompt", "crashed after drawing"),
        ("local_speak", "text", "disk full"), ("local_video", "prompt", "crashed while filming")])
    def test_a_tool_that_fails_leaves_the_old_file_alone(self, desktop, laptop, claude, files, state, tool, given, problem):
        laptop.route(state=state, desktop_name="big-mac", desktop_url=desktop.url)
        old = files / "keep.png"
        old.write_bytes(png())
        old.chmod(0o600)
        call = {"output_path": str(old), **({"image_path": str(old)} if tool == "local_image_edit" else {})}
        assert problem in claude.text(tool, **{given: "half"}, **call)
        assert old.read_bytes() == png() and [p.name for p in files.iterdir()] == ["keep.png"]
        claude.text(tool, **{given: "fine"}, **call)
        assert old.read_bytes().endswith(b":fine") and old.stat().st_mode & 0o777 == 0o600
        assert [p.name for p in files.iterdir()] == ["keep.png"]

    def test_a_tool_that_raises_is_an_error_not_a_second_run(self, desktop, laptop, claude):
        assert "no-such-model" in claude.error("local_generate", prompt="hi", model="no-such-model")
        assert not laptop.ollama.asked

    def test_with_the_desktop_away_it_runs_here_and_says_so(self, laptop, claude, files):
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{free.getsockname()[1]}"
        laptop.route(state="remote", desktop_name="big-mac", desktop_url=url)
        (files / "a.txt").write_text("read here")
        reply = claude.text("local_summarize", file_paths=[str(files / "a.txt")])
        assert reply.startswith("[Ran on this Mac: big-mac couldn't take it (ConnectError)]") and "read here" in reply
        assert laptop.ollama.asked

    def test_a_desktop_too_old_to_take_files_is_the_same_as_none(self, laptop, claude, files):
        (files / "a.txt").write_text("read here")
        laptop.route(state="remote", desktop_name="big-mac", desktop_url=laptop.url + "/no-such-route")
        assert claude.text("local_summarize", file_paths=[str(files / "a.txt")]).startswith(
            "[Ran on this Mac: big-mac couldn't take it (it answered HTTP 404)]")

    def test_the_menu_bars_reason_is_given(self, laptop, claude):
        laptop.route(state="fallback", desktop_name="big-mac", reason="big-mac is unreachable")
        assert claude.text("local_generate", prompt="hi").startswith("[Ran on this Mac: big-mac is unreachable]")
        assert claude.error("local_generate", prompt="hi", model="nope").startswith(
            "[Ran on this Mac: big-mac is unreachable]")

    def test_choosing_local_needs_no_note(self, desktop, laptop, claude):
        laptop.route(state="local", desktop_name="big-mac", desktop_url=desktop.url)
        assert "Ran on this Mac" not in claude.text("local_generate", prompt="hi")
        assert laptop.ollama.asked and not desktop.ollama.asked

    @pytest.mark.parametrize("answer, stay", [
        (b"HTTP/1.1 200 OK\r\n\r\n\n", False), (b"HTTP/1.1 200 OK\r\n\r\n\n", True),
        (b'HTTP/1.1 200 OK\r\n\r\n\n{"status": 200, "headers": {}, "length": 900}\n'
         b'{"output": 800, "result": {"content": []}}\nhalf an ima', False),
    ], ids=["before its reply", "gone silent", "halfway through the file"])
    def test_a_desktop_lost_while_working_is_an_error_not_a_second_run(self, laptop, claude, files, answer, stay):
        old = files / "keep.png"
        old.write_bytes(b"precious")
        with socket.create_server(("127.0.0.1", 0)) as listener:
            def desktop() -> None:
                connection, _ = listener.accept()
                with connection:
                    connection.recv(1 << 20)
                    connection.sendall(answer)
                    if stay:
                        connection.settimeout(SILENCE_LIMIT_S * 4)
                        connection.recv(1)
            threading.Thread(target=desktop, daemon=True).start()
            laptop.route(state="remote", desktop_name="big-mac",
                         desktop_url=f"http://127.0.0.1:{listener.getsockname()[1]}")
            assert "wasn't run again" in claude.error("local_image", prompt="x", output_path=str(old))
        assert [p.name for p in files.iterdir()] == ["keep.png"] and old.read_bytes() == b"precious"

    def test_a_tool_slower_than_the_silence_limit_is_fine(self, desktop, claude):
        desktop.ollama.delay_s = SILENCE_LIMIT_S * 2
        assert "patience" in claude.text("local_generate", prompt="patience")

    def test_starting_removes_only_what_a_killed_server_left(self, desktop, old_folders):
        left, in_use = old_folders
        assert not left.exists() and in_use.exists()


class TestLongPrompts:
    """Ollama's GGUF models drop the start of a prompt that doesn't fit, the
    instructions included, and answer anyway."""

    LONG = "word " * 6000

    @either_way
    @pytest.mark.parametrize("tool, given", [
        ("local_generate", {"prompt": LONG}),
        ("local_vision", {"prompt": LONG, "image_paths": ["a.png"]}),
        ("local_computer_use", {"intent": LONG, "screenshot_path": "a.png"}),
        ("local_embed", {"texts": ["short", LONG]})])
    def test_are_refused(self, desktop, laptop, claude, files, state, tool, given):
        laptop.route(state=state, desktop_name="big-mac", desktop_url=desktop.url)
        (files / "a.png").write_bytes(png())
        placed = {name: str(files / value) if value == "a.png" else [str(files / "a.png")]
                  if value == ["a.png"] else value for name, value in given.items()}
        assert "exceeds the available context size" in str(claude.call(tool, **placed))

    def test_a_search_still_covers_files_longer_than_the_model_reads(self, laptop, claude, files):
        (files / "long.txt").write_text("a " * 4000)
        assert "long.txt" in claude.text("local_similarity_search", query="a", file_paths=[str(files / "long.txt")])


class TestCancelling:
    def test_it_stops_the_desktops_work_and_nothing_else(self, desktop, laptop, claude, files):
        (files / "a.txt").write_text("stop me")
        desktop.ollama.delay_s = 5
        other = ToolCaller(laptop)
        with ThreadPoolExecutor(2) as pool:
            pool.submit(lambda: claude.call("local_summarize", file_paths=[str(files / "a.txt")]))
            assert desktop.ollama.arrived.wait(5)
            desktop.ollama.delay_s = HEARTBEAT_S * 2
            beside = pool.submit(other.text, "local_generate", prompt="carry on")
            claude.cancel_last()
            assert desktop.ollama.left.wait(2)
            assert "carry on" in beside.result()
        assert wait_for(lambda: not forwarded_folders(desktop))
        assert "Traceback" not in desktop.log() + laptop.log()

    @either_way
    @pytest.mark.parametrize("tool, given", [("local_image", "prompt"), ("local_speak", "text")])
    def test_what_cant_be_stopped_leaves_nothing_behind(self, desktop, laptop, claude, files, state, tool, given):
        laptop.route(state=state, desktop_name="big-mac", desktop_url=desktop.url)
        old = files / "keep.png"
        old.write_bytes(b"precious")
        with ThreadPoolExecutor(1) as pool:
            pool.submit(lambda: claude.call(tool, **{given: "slow"}, output_path=str(old)))
            time.sleep(1)
            claude.cancel_last()
            time.sleep(2.5)
        assert [p.name for p in files.iterdir()] == ["keep.png"] and old.read_bytes() == b"precious"
        assert not forwarded_folders(desktop)

    def test_a_drawing_keeps_its_folder_until_it_really_ends(self, desktop, claude, files):
        """mflux can't be stopped, and the next image waits for it."""
        with ThreadPoolExecutor(1) as pool:
            pool.submit(lambda: claude.call("local_image", prompt="slow", output_path=str(files / "a.png")))
            assert wait_for(lambda: forwarded_folders(desktop))
            time.sleep(0.5)
            claude.cancel_last()
            time.sleep(0.5)
            assert forwarded_folders(desktop)
            assert wait_for(lambda: not forwarded_folders(desktop))
        assert not (files / "a.png").exists()


class TestBackgroundJobs:
    def collect(self, claude: ToolCaller, job: str) -> str:
        assert wait_for(lambda: "still running" not in (reply := claude.text("local_collect", job_id=job))
                        and self.keep(reply))
        return self.reply

    def keep(self, reply: str) -> bool:
        self.reply = reply
        return True

    def start(self, claude: ToolCaller, **arguments) -> str:
        return claude.text("local_dispatch", **arguments).partition("dispatched: ")[2][:8]

    def test_started_in_remote_and_collected_after_switching(self, desktop, laptop, claude, files):
        (files / "a.txt").write_text("context that travelled")
        job = self.start(claude, prompt="think", context_files=[str(files / "a.txt")])
        laptop.route(state="local", desktop_name="big-mac", desktop_url=desktop.url)
        reply = self.collect(claude, job)
        assert "context that travelled" in reply and "sp-files" not in reply
        assert wait_for(desktop.logged) and desktop.logged()[0]["machine"] == "reading-mac"

    def test_started_here_and_collected_in_remote(self, desktop, laptop, claude):
        laptop.route(state="local", desktop_name="big-mac", desktop_url=desktop.url)
        job = self.start(claude, prompt="think here")
        laptop.route(state="remote", desktop_name="big-mac", desktop_url=desktop.url)
        assert "think here" in self.collect(claude, job)

    def test_an_unreachable_desktop_isnt_an_unknown_job(self, desktop, laptop, claude):
        job = self.start(claude, prompt="think")
        laptop.route(state="fallback", desktop_name="big-mac", desktop_url="http://127.0.0.1:1",
                     reason="big-mac is unreachable")
        assert "may still be there" in claude.error("local_collect", job_id=job)

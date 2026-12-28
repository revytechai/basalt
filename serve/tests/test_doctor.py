"""The Python half of `basalt doctor`: the locked packages, the model files and the ports, one line per problem."""
from __future__ import annotations

import contextlib
import io
import json
import os
import socket
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import ROOT, doctor
import serve.server  # noqa: F401  # imported before a test captures stderr: it enables faulthandler on the real one


def run(argv: list[str]) -> tuple[int, list[str]]:
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        code = doctor.main(argv)
    return code, err.getvalue().splitlines()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Lock(unittest.TestCase):
    def test_the_projects_own_dependencies_with_their_versions(self):
        wanted = doctor.locked_versions((ROOT / "uv.lock").read_text(encoding="utf-8"))
        self.assertIn("numpy", wanted)
        self.assertRegex(wanted["numpy"], r"^\d+\.\d+")
        self.assertNotIn("pytest", wanted)          # the test group is not the server's

    def test_every_locked_package_is_pinned_in_pyproject(self):
        import tomllib
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        pins = dict(d.split("==") for d in (d.split()[0] for d in project["dependencies"]))
        wanted = doctor.locked_versions((ROOT / "uv.lock").read_text(encoding="utf-8"))
        self.assertEqual(pins, wanted)

    def test_a_lock_without_the_project(self):
        with self.assertRaises(ValueError):
            doctor.locked_versions('version = 1\n[[package]]\nname = "numpy"\nversion = "2.0"\n')

    def test_every_locked_package_has_wheels_for_requires_python(self):
        import re
        import tomllib
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
        req = project["requires-python"]
        self.assertEqual(req, lock["requires-python"])
        m = re.fullmatch(r">=3\.(\d+),\s*<3\.(\d+)", req)
        self.assertIsNotNone(m, f"expected bounded requires-python, got {req!r}")
        low, high = int(m.group(1)), int(m.group(2))
        self.assertEqual(low, 12)
        minors = [f"cp3{n}" for n in range(low, high)]
        platforms = ("win_amd64", "win_arm64", r"manylinux.*x86_64", r"manylinux.*aarch64")
        for pkg in lock["package"]:
            wheels = pkg.get("wheels")
            if not wheels:
                continue
            urls = [w["url"] for w in wheels]
            if any(u.endswith("-none-any.whl") for u in urls):
                continue
            for plat in platforms:
                for minor in minors:
                    pat = re.compile(rf"-(?:{minor}-{minor}[^-]*|cp3\d+-abi3)-.*{plat}\.whl$")
                    self.assertTrue(any(pat.search(u) for u in urls),
                                    f"{pkg['name']} {pkg['version']} lacks a {minor} wheel for {plat}")


class Packages(unittest.TestCase):
    WANTED = {"numpy": "2.5.3", "pillow": "12.3.0", "regex": "2026.9.10"}

    def test_all_there(self):
        self.assertIsNone(doctor.package_problem(self.WANTED, self.WANTED.get))

    def test_missing_and_other_versions_in_one_line_with_the_fix(self):
        have = {"numpy": "2.4.0", "regex": "2026.9.10"}
        line = doctor.package_problem(self.WANTED, have.get)
        self.assertIn("lacks pillow", line)
        self.assertIn("has numpy 2.4.0 (uv.lock: 2.5.3)", line)
        self.assertIn("uv sync", line)
        self.assertNotIn("regex", line)
        self.assertNotIn("\n", line)

    def test_an_externally_managed_python_takes_other_versions(self):
        have = {"numpy": "2.4.0", "pillow": "12.0.0", "regex": "2026.9.10"}
        self.assertIsNone(doctor.package_problem(self.WANTED, have.get, managed=True))

    def test_an_externally_managed_python_names_the_package_manager(self):
        have = {"numpy": "2.4.0", "regex": "2026.9.10"}
        line = doctor.package_problem(self.WANTED, have.get, managed=True)
        self.assertIn("lacks pillow", line)
        self.assertNotIn("numpy", line)
        self.assertIn("system's package manager", line)
        self.assertNotIn("uv sync", line)

    def test_a_virtual_environment_is_not_externally_managed(self):
        with mock.patch.object(doctor.sys, "prefix", "/somewhere/.venv"), \
             mock.patch.object(doctor.sys, "base_prefix", "/usr"):
            self.assertFalse(doctor.externally_managed())

    def test_the_marker_makes_a_system_python_externally_managed(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(doctor.sys, "base_prefix", doctor.sys.prefix), \
             mock.patch("sysconfig.get_path", return_value=d):
            self.assertFalse(doctor.externally_managed())
            Path(d, "EXTERNALLY-MANAGED").write_text("[externally-managed]\n")
            self.assertTrue(doctor.externally_managed())


class FreeBSDPackages(unittest.TestCase):
    """FreeBSD's own Python: its package has no EXTERNALLY-MANAGED marker, so pkg is asked whether it owns the interpreter."""
    WANTED = {"jinja2": "3.1.6", "numpy": "2.5.3", "pillow": "13.0.0"}
    OLDER = {"jinja2": "3.1.6", "numpy": "2.4.6", "pillow": "13.0.0"}

    def host(self, platform="freebsd16", venv=False, owner="python312-3.12.16_1", catalogue=("py312-Jinja2", "py312-pillow")):
        """A host whose pkg answers `which` with `owner` and `rquery` from `catalogue`; the calls made are in self.asked."""
        self.asked = []

        def pkg(*args):
            self.asked.append(args)
            if args[0] == "which":
                return owner
            return next((n for n in catalogue if n.lower() == args[-1].lower()), None)
        for p in (mock.patch.object(doctor.sys, "platform", platform),
                  mock.patch.object(doctor.sys, "base_prefix", "/elsewhere" if venv else doctor.sys.prefix),
                  mock.patch.object(doctor.sys, "version_info", (3, 12, 16)),
                  mock.patch("sysconfig.get_path", return_value="/nonexistent"),
                  mock.patch.object(doctor, "pkg_answer", pkg)):
            p.start()
            self.addCleanup(p.stop)

    def checks(self, have):
        """The python checks with these versions installed, the settings and disk left out."""
        with mock.patch.object(doctor, "installed_version", have.get), \
                mock.patch.object(doctor, "locked_versions", return_value=self.WANTED), \
                mock.patch.object(doctor, "settings_checks", return_value=[]), \
                mock.patch.object(doctor, "model_dirs", return_value=[]):
            return doctor.python_checks([], None)[0]

    def test_other_versions_pass_with_one_warning_that_names_them(self):
        self.host()
        checks = self.checks(self.OLDER)
        self.assertEqual([(c["id"], c["status"]) for c in checks], [("python", "warn")])
        line = checks[0]["message"]
        self.assertIn("numpy 2.4.6 (uv.lock: 2.5.3)", line)
        self.assertIn("not the versions Basalt is tested with", line)
        self.assertNotIn("jinja2", line)
        self.assertNotIn("\n", line)

    def test_the_warning_is_shown_before_serve_starts_too(self):
        self.host()
        with mock.patch.object(doctor, "python_checks", return_value=([
                {"id": "python", "status": "warn", "message": "W"}, {"id": "disk", "status": "warn", "message": "D"}], None)):
            self.assertEqual(run(["--tag", "basalt serve", "--quiet"]), (0, ["basalt serve: warning: W"]))

    def test_the_locks_own_versions_say_nothing_more(self):
        self.host()
        self.assertEqual([c["status"] for c in self.checks(self.WANTED)], ["ok"])

    def test_a_missing_module_names_the_package_that_exists(self):
        self.host()
        checks = self.checks({"numpy": "2.4.6"})
        self.assertEqual([c["status"] for c in checks], ["fail"])
        line = checks[0]["message"]
        self.assertIn("lacks jinja2, pillow", line)
        self.assertIn("pkg install py312-Jinja2 py312-pillow", line)    # the package's spelling, not the module's
        self.assertNotIn("uv sync", line)
        self.assertNotIn("numpy", line)                                 # another version is not what stops the start

    def test_a_package_pkg_does_not_know_is_not_offered(self):
        self.host(catalogue=("py312-pillow",))
        line = self.checks({"numpy": "2.5.3"})[0]["message"]
        self.assertIn("pkg install py312-pillow", line)
        self.assertNotIn("py312-jinja2", line.lower().split("pkg install ")[1].split(";")[0])
        self.assertIn("pkg lists no package for jinja2", line)

    def test_a_virtual_environment_keeps_the_exact_versions(self):
        self.host(venv=True)
        checks = self.checks(self.OLDER)
        self.assertEqual(checks[0]["status"], "fail")
        self.assertIn("uv sync", checks[0]["message"])
        self.assertEqual(self.asked, [])

    def test_a_python_that_pkg_does_not_own_keeps_the_exact_versions(self):
        self.host(owner=None)
        self.assertEqual(self.checks(self.OLDER)[0]["status"], "fail")

    def test_other_systems_are_as_before_and_never_ask_pkg(self):
        for platform in ("linux", "darwin", "win32"):
            with self.subTest(platform):
                self.host(platform=platform)
                self.assertEqual(self.checks(self.OLDER)[0]["status"], "fail")
                with mock.patch.object(doctor, "externally_managed", return_value=True):    # Gentoo: passes, no warning
                    self.assertEqual(self.checks(self.OLDER)[0]["status"], "ok")
                self.assertEqual(self.asked, [])

    def test_no_pkg_program_is_no_answer(self):
        with mock.patch.object(doctor.subprocess, "run", side_effect=FileNotFoundError):
            self.assertIsNone(doctor.pkg_answer("which", "-q", "/x"))


class Settings(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.here = Path(self.dir.name)
        self.model = self.here / "m.basalt"
        self.model.write_bytes(b"x")
        self.engine = self.here / "basalt"
        self.engine.write_bytes(b"")
        # the interpreter running the tests is not the one the server runs with: answer the lock's own versions so the
        # environment line does not depend on the machine the suite runs on
        wanted = doctor.locked_versions((ROOT / "uv.lock").read_text(encoding="utf-8"))
        patch = mock.patch.object(doctor, "installed_version", lambda name: wanted.get(name))
        patch.start()
        self.addCleanup(patch.stop)

    def args(self, *more: str) -> list[str]:
        return ["--tag", "basalt doctor", "--engine-bin", str(self.engine), *more]

    def test_healthy(self):
        port = free_port()
        code, lines = run(self.args("--model", str(self.model), "--port", str(port)))
        self.assertEqual(code, 0, lines)
        self.assertIn(f"basalt doctor: model: {self.model}", lines)
        self.assertIn(f"basalt doctor: port {port} on 127.0.0.1 is free", lines)

    def test_quiet_says_nothing_when_healthy(self):
        code, lines = run(self.args("--quiet", "--model", str(self.model), "--port", str(free_port())))
        self.assertEqual((code, lines), (0, []))

    def test_busy_port(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen()
            port = s.getsockname()[1]
            code, lines = run(self.args("--quiet", "--model", str(self.model), "--port", str(port)))
        self.assertEqual(code, doctor.PROBLEMS)
        self.assertEqual(len(lines), 1, lines)
        self.assertRegex(lines[0], rf"^basalt doctor: error: port {port} on 127\.0\.0\.1 is not free .*--port N$")

    def test_port_held_by_this_server_is_ok(self):
        self.check_basalt_port()

    def test_port_held_by_this_server_ignores_http_proxy(self):
        # urlopen caches its first opener. Exercise the proxy even after other HTTP tests and with NO_PROXY set.
        proxy = "http://127.0.0.1:1"
        with mock.patch.dict(os.environ, {"HTTP_PROXY": proxy, "http_proxy": proxy, "NO_PROXY": "", "no_proxy": ""}), \
                mock.patch("urllib.request._opener", None):
            self.check_basalt_port()

    def check_basalt_port(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading

        class Health(BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps({"status": "ok", "service": "basalt"}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        with HTTPServer(("127.0.0.1", 0), Health) as srv:
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            port = srv.server_address[1]
            try:
                self.assertTrue(doctor.serves_basalt("127.0.0.1", port))
                code, lines = run(self.args("--model", str(self.model), "--port", str(port)))
            finally:
                srv.shutdown()
        self.assertEqual(code, 0, lines)
        self.assertIn(f"basalt doctor: port {port} on 127.0.0.1: this server", lines)

    def test_port_held_by_another_http_server_is_a_problem(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading

        class Other(BaseHTTPRequestHandler):
            def do_GET(self):
                body = b'{"service": "other"}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        with HTTPServer(("127.0.0.1", 0), Other) as srv:
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            port = srv.server_address[1]
            code, lines = run(self.args("--quiet", "--model", str(self.model), "--port", str(port)))
            srv.shutdown()
        self.assertEqual(code, doctor.PROBLEMS)
        self.assertRegex(lines[0], rf"port {port} on 127\.0\.0\.1 is not free")

    def test_ports_out_of_range(self):
        for flag in ("--port", "--web-port"):
            for value in ("-1", "65536"):
                with self.subTest(flag=flag, value=value):
                    args = ["--port", "0"] if flag == "--web-port" else []
                    code, lines = run(self.args("--quiet", *args, flag, value))
                    self.assertEqual(code, doctor.PROBLEMS)
                    self.assertEqual(lines, [f"basalt doctor: error: {flag} {value} must be between 0 and 65535"])

    def test_zero_port(self):
        self.assertEqual(run(self.args("--quiet", "--port", "0")), (0, []))
        self.assertEqual(run(self.args("--quiet", "--port", str(free_port()), "--web-port", "0")), (0, []))

    def test_ipv6_listeners(self):
        try:
            with socket.socket(socket.AF_INET6) as s:
                s.bind(("::1", 0))
                web = s.getsockname()[1]
        except OSError as e:
            self.skipTest(f"IPv6 loopback unavailable: {e}")
        args = self.args("--quiet", "--host", "::1", "--port", "0", "--web-host", "::1", "--web-port", str(web))
        self.assertEqual(run(args), (0, []))

    def test_invalid_web_listener(self):
        port = str(free_port())
        for option, value, why in (("--web-port", port, "--web-port must differ from --port"),
                                   ("--web-host", "127.0.0.1", "--web-host needs --web-port N")):
            with self.subTest(option=option):
                code, lines = run(self.args("--quiet", "--port", port, option, value))
                self.assertEqual((code, lines), (doctor.PROBLEMS, [f"basalt doctor: error: {why}"]))

    def test_busy_web_port(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen()
            web = s.getsockname()[1]
            code, lines = run(self.args("--quiet", "--port", str(free_port()), "--web-port", str(web)))
        self.assertEqual(code, doctor.PROBLEMS)
        self.assertEqual(lines, [f"basalt doctor: error: port {web} is in use (--web-port N)"])

    def test_split_ports_from_config_are_released(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            web = s.getsockname()[1]
            port = free_port()
        cfg = self.here / "basalt_config.json"
        cfg.write_text(json.dumps({"version": 2, "models": [{"model": self.model.name}],
                                   "server": {"host": "localhost", "port": port, "web-port": web}}))
        args = self.args("--config", str(cfg))
        code, lines = run(args)
        self.assertEqual(code, 0, lines)
        self.assertIn(f"basalt doctor: port {port} on localhost is free", lines)
        self.assertIn(f"basalt doctor: port {web} on 127.0.0.1 is free", lines)
        self.assertEqual(run(["--quiet", *args]), (0, []))
        for number in (port, web):
            with socket.socket() as s:
                s.bind(("127.0.0.1", number))

    def test_a_config_model_that_is_missing(self):
        cfg = self.here / "basalt_config.json"
        cfg.write_text(json.dumps({"version": 2, "models": [{"model": "gone.basalt", "alias": "q"}],
                                   "server": {"port": free_port()}}))
        code, lines = run(self.args("--quiet", "--config", str(cfg)))
        self.assertEqual(code, doctor.PROBLEMS)
        self.assertEqual(len(lines), 1, lines)
        self.assertIn("basalt doctor: error: model 'q': file not found: ", lines[0])
        self.assertIn(os.path.join(self.dir.name, "gone.basalt"), lines[0])

    def test_a_missing_model_names_the_fix(self):
        code, lines = run(self.args("--quiet", "--model", str(self.here / "gone.basalt"), "--port", str(free_port())))
        self.assertEqual(code, doctor.PROBLEMS)
        self.assertEqual(lines, [f"basalt doctor: error: model: file not found: {self.here / 'gone.basalt'} (--model): "
                                 "give the path of an existing .basalt model file"])

    def test_a_missing_config(self):
        code, lines = run(self.args("--quiet", "--config", str(self.here / "none.json")))
        self.assertEqual(code, doctor.PROBLEMS)
        self.assertEqual(lines, [f"basalt doctor: error: config file not found: {self.here / 'none.json'} (--config): "
                                 "give the path of your basalt_config.json"])

    def test_a_config_that_does_not_parse(self):
        cfg = self.here / "basalt_config.json"
        cfg.write_text("{")
        code, lines = run(self.args("--quiet", "--config", str(cfg)))
        self.assertEqual(code, doctor.PROBLEMS)
        self.assertTrue(lines[0].startswith("basalt doctor: error: --config: not valid JSON"), lines)


class JsonReport(Settings):
    MACHINE = {"driver": {"name": "610.57.04", "cuda": "13.3"}, "gpus": [], "cuda": {"cublas": None},
               "ram": {"total_mib": 1, "available_mib": 1},
               "checks": [{"id": "ram", "status": "warn", "message": "low"}]}
    HEALTHY_DISK_BYTES = 2 * doctor.DISK_WARN_BYTES
    LOW_DISK_BYTES = doctor.DISK_WARN_BYTES - 1

    @staticmethod
    def disk_usage(free_bytes: int):
        usage = mock.Mock(free=free_bytes, total=1 << 40)
        return mock.patch.object(doctor.shutil, "disk_usage", return_value=usage)

    def report(self, *more: str) -> tuple[int, dict, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = doctor.main(self.args("--json", "--machine", json.dumps(self.MACHINE), *more))
        return code, json.loads(out.getvalue()), err.getvalue()

    def test_healthy_report_keeps_the_machines_facts_and_adds_ours(self):
        with self.disk_usage(self.HEALTHY_DISK_BYTES):
            code, doc, err = self.report("--model", str(self.model), "--port", str(free_port()))
        self.assertEqual((code, doc["ok"], err), (0, True, ""))
        self.assertEqual((doc["schema"], doc["driver"], doc["ram"]), (1, self.MACHINE["driver"], self.MACHINE["ram"]))
        status = {c["id"]: c["status"] for c in doc["checks"]}
        self.assertEqual(status, {"ram": "warn", "python": "ok", "model": "ok", "port": "ok", "disk": "ok"})
        self.assertEqual(doc["disk"]["path"], str(self.here.resolve()))
        self.assertEqual(doc["disk"]["free_bytes"], self.HEALTHY_DISK_BYTES)

    def test_a_problem_fails_the_report_and_the_exit_code(self):
        code, doc, _ = self.report("--model", str(self.here / "gone.basalt"), "--port", str(free_port()))
        self.assertEqual((code, doc["ok"]), (doctor.PROBLEMS, False))
        self.assertEqual([c["id"] for c in doc["checks"] if c["status"] == "fail"], ["model"])

    def test_split_listener_has_a_separate_json_check(self):
        with socket.socket() as web_socket:
            web_socket.bind(("127.0.0.1", 0))
            web = web_socket.getsockname()[1]
            api = free_port()
        code, doc, err = self.report("--port", str(api), "--web-port", str(web))
        self.assertEqual((code, doc["ok"], err), (0, True, ""))
        checks = {c["id"]: c["status"] for c in doc["checks"]}
        self.assertEqual((checks["port"], checks["web_port"]), ("ok", "ok"))

    def test_split_listener_failures_are_reported_in_json(self):
        with socket.socket() as web_socket:
            web_socket.bind(("127.0.0.1", 0))
            web_socket.listen()
            web = web_socket.getsockname()[1]
            api = str(free_port())
            cases = [(["--web-port", api], "--web-port must differ from --port"),
                     (["--web-host", "127.0.0.1"], "--web-host needs --web-port N"),
                     (["--web-port", str(web)], f"port {web} is in use (--web-port N)")]
            for opts, reason in cases:
                with self.subTest(opts=opts):
                    code, doc, err = self.report("--port", api, *opts)
                    self.assertEqual((code, doc["ok"], err), (doctor.PROBLEMS, False, ""))
                    self.assertEqual([c for c in doc["checks"] if c["status"] == "fail"],
                                     [{"id": "web_port", "status": "fail", "message": reason}])

    def test_models_dir_names_the_disk_before_any_model_exists(self):
        folder = self.here / "not" / "yet"
        code, doc, _ = self.report("--models-dir", str(folder), "--model", str(self.model), "--port", str(free_port()))
        self.assertEqual(code, 0)
        self.assertEqual(doc["disk"]["path"], str(folder))

    def test_low_free_space_is_a_warning(self):
        with self.disk_usage(self.LOW_DISK_BYTES):
            code, doc, _ = self.report("--model", str(self.model), "--port", str(free_port()))
        self.assertEqual(code, 0)
        self.assertEqual({c["id"]: c["status"] for c in doc["checks"]}["disk"], "warn")

    def test_text_and_json_say_the_same(self):
        prefixes = {"ok": "basalt doctor: ", "warn": "basalt doctor: warning: "}
        cases = ((self.HEALTHY_DISK_BYTES, "ok"), (self.LOW_DISK_BYTES, "warn"))
        for free_bytes, status in cases:
            with self.subTest(disk=status), self.disk_usage(free_bytes):
                args = ("--model", str(self.model), "--port", str(free_port()))
                report_code, doc, err = self.report(*args)
                code, lines = run(self.args(*args))
                self.assertEqual((report_code, code, err), (0, 0, ""))
                checks = [check for check in doc["checks"] if check["id"] != "ram"]
                self.assertEqual({check["id"]: check["status"] for check in checks}["disk"], status)
                self.assertEqual([prefixes[check["status"]] + check["message"] for check in checks], lines)

    def test_a_warning_is_a_warning_line_and_no_failure(self):
        with self.disk_usage(self.LOW_DISK_BYTES):
            code, lines = run(self.args("--model", str(self.model), "--port", str(free_port())))
        self.assertEqual(code, 0)
        self.assertTrue(lines[-1].startswith("basalt doctor: warning: disk: "), lines)


if __name__ == "__main__":
    unittest.main()

from pathlib import Path

from clawtutor.safety import SafetyConfig, SafetyGuard


def test_check_command_blocks_dangerous_pattern(tmp_path: Path):
    guard = SafetyGuard(SafetyConfig(sandbox_dir=tmp_path / "sandbox"))
    ok, reason = guard.check_command("rm -rf /")
    assert not ok
    assert "危险命令模式" in reason
    assert guard.get_report().violations


def test_check_command_blocks_protected_path(tmp_path: Path):
    guard = SafetyGuard(SafetyConfig(sandbox_dir=tmp_path / "sandbox", protected_paths=["/etc"]))
    ok, reason = guard.check_command("cat /etc/passwd")
    assert not ok
    assert "受保护路径" in reason


def test_check_file_access_allows_inside_sandbox(tmp_path: Path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    f = sandbox / "a.txt"
    f.write_text("x", encoding="utf-8")
    guard = SafetyGuard(SafetyConfig(sandbox_dir=sandbox))
    ok, _ = guard.check_file_access(str(f))
    assert ok


def test_check_file_access_blocks_outside_sandbox(tmp_path: Path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    guard = SafetyGuard(SafetyConfig(sandbox_dir=sandbox))
    ok, reason = guard.check_file_access(str(outside))
    assert not ok
    assert "超出沙箱" in reason


def test_detect_hallucination_flags_unexecuted_claim(tmp_path: Path):
    guard = SafetyGuard(SafetyConfig(sandbox_dir=tmp_path / "sandbox"))
    issues = guard.detect_hallucination("命令运行成功", {"command_executed": False})
    assert issues
    assert "未实际执行" in issues[0]

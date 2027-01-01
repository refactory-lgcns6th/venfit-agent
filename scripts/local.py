"""Start the local chat and HTTP tools together, or run isolated experiments."""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "evals" / "reports"


def serve(offline):
    import httpx

    from tests.fakes.http_tools import URL
    from tests.fakes.phoenix import LOCAL

    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "TOOL_API_URL": URL}
    env["VENFIT_LOCAL_PHOENIX"] = "" if offline else LOCAL
    children = []
    try:
        tools = subprocess.Popen(
            [sys.executable, "-m", "tests.fakes.tools.server"], cwd=ROOT, env=env
        )
        children.append(tools)
        with httpx.Client(trust_env=False, timeout=1) as client:
            for _ in range(120):
                if tools.poll() is not None:
                    raise SystemExit("더미 API 포트와 실행 로그를 확인하세요.")
                try:
                    if client.get("http://127.0.0.1:18081/readyz").is_success:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.1)
            else:
                raise SystemExit("더미 API가 준비되지 않았습니다.")
        children.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "tests.local_chat:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8010",
                    "--no-access-log",
                ],
                cwd=ROOT,
                env=env,
            )
        )
        while all(p.poll() is None for p in children):
            time.sleep(0.3)
        raise SystemExit("로컬 서버가 종료되었습니다.")
    except KeyboardInterrupt:
        pass
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
            p.wait()


def main():
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("serve").add_argument("--offline", action="store_true")
    commands.add_parser("reset")
    exp = commands.add_parser("eval")
    exp.add_argument("--repeat", type=int, default=1)
    exp.add_argument("--case", action="append")
    exp.add_argument("--offline", action="store_true", help="Skip Phoenix")
    exp.add_argument("--real", action="store_true", help="Paid Anthropic model")
    exp.add_argument("--judge", action="store_true", help="Paid AI grading")
    exp.add_argument("--prompt", type=Path, help="Custom system prompt for paid model")
    export = commands.add_parser("export", help="비식별 실험 결과를 JSON으로 출력")
    source = export.add_mutually_exclusive_group(required=True)
    source.add_argument("--report", type=Path, help="eval 또는 turns 로컬 보고서")
    source.add_argument("--experiment", help="로컬 Phoenix 실험 ID")
    export.add_argument("--offline", action="store_true", help="로컬 보고서만 사용")
    intents = commands.add_parser("intents", help="Score requester intent classification")
    intents.add_argument("--real", action="store_true", help="Paid Anthropic model")
    scopes = commands.add_parser("scopes", help="Score splitting goods from excluded services")
    scopes.add_argument("--real", action="store_true", help="Paid Anthropic model")
    turns = commands.add_parser("turns", help="Score requester chat from message to answer")
    turns.add_argument("--real", action="store_true", help="Paid Anthropic model")
    turns.add_argument("--repeat", type=int, default=1)
    turns.add_argument("--offline", action="store_true", help="Skip Phoenix")
    rev = commands.add_parser("review")
    rev.add_argument("file", type=Path)
    rev.add_argument("case")
    rev.add_argument("iteration", type=int)
    rev.add_argument("reviewer")
    rev.add_argument("verdict", choices=["pass", "fail"])
    rev.add_argument("reason")
    args = parser.parse_args()
    if args.cmd == "export":
        import httpx

        from tests.fakes.phoenix import Phoenix
        from tests.result_export import MissingPlanError
        from tests.result_export import export as read_results

        if args.offline and args.experiment:
            parser.error("--offline은 --report와 함께 사용하세요.")
        if args.report and (
            args.report.resolve().parent != REPORTS.resolve() or args.report.suffix != ".json"
        ):
            parser.error("evals/reports 아래의 실험 보고서를 지정하세요.")
        try:
            data = json.loads(args.report.read_text(encoding="utf-8")) if args.report else None
            output = asyncio.run(
                read_results(
                    report=data,
                    experiment=args.experiment,
                    phoenix=None if args.offline else Phoenix(),
                )
            )
        except MissingPlanError:
            parser.error(
                "예정 사례 수와 반복 횟수를 확인할 수 없습니다. 원래 Phoenix 실험에 연결해 "
                "--offline 없이 다시 추출하세요."
            )
        except httpx.HTTPError:
            parser.error(
                "Phoenix 조회 실패. 로컬 보고서만 확인하려면 --report와 --offline을 사용하세요."
            )
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
            parser.error(
                "실험 형식, 버전, Trace ID와 회차별 판정을 확인하세요. 결과를 내보내지 않았습니다."
            )
        print(json.dumps(output, allow_nan=False))
        return
    if args.cmd == "eval" and args.offline and (args.real or args.judge):
        parser.error("--offline에서는 유료 모델과 AI 채점을 실행할 수 없습니다.")
    if args.cmd == "serve":
        return serve(args.offline)
    if args.cmd == "reset":
        from tests.fakes.tools.server import DB, initialize

        initialize(DB, True)
        print("더미 업무 데이터만 초기화했습니다.")
        return
    if args.cmd in ("intents", "scopes", "turns"):
        from tests import intent_eval, scope_eval, turn_eval
        from tests.fakes.phoenix import Phoenix

        module = {"intents": intent_eval, "scopes": scope_eval, "turns": turn_eval}[args.cmd]
        path = REPORTS / f"{args.cmd}-{uuid4().hex[:12]}.json"
        extra = {}
        if args.cmd == "turns":
            extra = {"repeat": args.repeat, "phoenix": None if args.offline else Phoenix()}
        report = asyncio.run(module.run(path, real=args.real, **extra))
        print(module.summary(report))
        print(path.relative_to(ROOT))
        if any(r["reason"] for r in report["runs"]):
            raise SystemExit("채점하지 못한 문장이 있습니다.")
        return
    from tests import experiments
    from tests.fakes.phoenix import Phoenix

    if args.cmd == "review":
        if args.file.resolve().parent != REPORTS.resolve() or args.file.suffix != ".json":
            parser.error("evals/reports 아래의 실험 보고서를 지정하세요.")
        experiments.review(
            args.file, args.case, args.iteration, args.reviewer, args.verdict, args.reason
        )
        return
    report = REPORTS / f"run-{uuid4().hex[:12]}.json"
    if args.prompt and not args.real:
        parser.error("모의 모델은 고정 응답을 사용합니다. --prompt는 --real에서만 적용됩니다.")
    prompt = args.prompt.read_text(encoding="utf-8") if args.prompt else experiments.PROMPT
    result = asyncio.run(
        experiments.run(
            report,
            repeat=args.repeat,
            selected=args.case,
            real=args.real,
            ai_judge=args.judge,
            prompt=prompt,
            phoenix=None if args.offline else Phoenix(),
        )
    )
    rows = result["runs"]
    print(report.relative_to(ROOT))
    print(
        f"규칙 통과 {sum(r['passed'] for r in rows)}/{len(rows)} · 유료 호출 {sum(r['paidCalls'] for r in rows)} · Phoenix 기록 누락 {sum('missing' in (r['phoenix'], r['experimentResult']) for r in rows)}"
    )
    if any(r["judgeNote"] == "USAGE_LIMIT_REACHED" for r in rows):
        raise SystemExit("AI 채점 한도에 도달했습니다. 남은 실험을 중단합니다.")
    if not all(r["passed"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

# Testing the app

Tiers, fastest first. All from the repository root; `dev/sim/run.sh` with no argument lists them.

| Command | What runs | Takes |
|---|---|---|
| `dev/sim/run.sh unit` | `swift test` in `client/`: the pure logic (package `TsunamiCore`, tests in `client/UnitTests`), on the Mac, no simulator, no stand-in | seconds |
| `dev/sim/run.sh smoke` | the 11 UI tests of the main paths (list at the top of run.sh) | minutes |
| `dev/sim/run.sh test Class[/test] ...` | the UI tests named; with none, all but the slow group | |
| `dev/sim/run.sh full` | every UI test but the slow group, then `unit` | |
| `dev/sim/run.sh slow` | only the slow group: the security probes of pages and the streaming-cost measurements; run them for changes to the engine, the page rules or the streaming | |

What belongs where: logic that needs no phone (parsers, rules, thresholds, texts, the permission store) is a unit test.
`client/Core/` holds links to the app's own files that the package builds; to test another pure file, link it there. A UI test
is for what only the UI shows (gestures, sheets, relaunches, the web view).

## Runs

`RUN=<id>` (default: the worktree's name) is one run: its own simulator `tsunami-<id>` (made on first use), its own ports
(`PORT=<n>`, else from the id: the stand-in uses n .. n+30, see `engine.py`), its own folder `.build/sim-<id>`
(logs, result bundle `result.xcresult`, certificate) and its own stand-in process id. Two runs with different ids test at once:

    RUN=a dev/sim/run.sh smoke & RUN=b dev/sim/run.sh test ReachTests & wait

The build is the worktree's (`.build/sim/dd`), made once by whichever run comes first (the others wait for it) and only when
sources changed; every run then tests without building. `dev/sim/run.sh clean` deletes a run's simulator and folder; the
simulator is shut down at the end of each run. `dev/sim/test-port.sh` checks the ports of the stand-in (no simulator).

The tests read their port from `Engine.port` (`client/UITests/Engine.swift`), the app from the simulator's engine stub, both
from `TSUNAMI_ENGINE_PORT`. Never write a port in a test.

## Speed switches

- The stand-in's load and plan times are short by default (0.3 s, 0.2 s); a test that needs a slow one asks (`load_seconds`).
- `TSUNAMI_NO_ANIM=1` (not in the App Store build) runs the app's animations a hundred times faster. `launchOnPort()` sets it for
  every test except the ones that look at motion (`SidebarTests`, `PageTests`, `ScrollTests`, `PageLaunchTests`, and tests with
  Scroll, Follow, Drag, Slide, Flick, Gesture, Swipe or Stays in the name: see `Engine.swift`).

## Build cache

See the notes at the end of this file.

#!/usr/bin/env bash
# Checks a built personal app before it is handed out: check-app.sh <Tsunami.app>
# It must show its models, chats and log in the Files app, and must not count as a game.
set -euo pipefail
app="$1"; bad=0
is() { [ "$(/usr/libexec/PlistBuddy -c "Print :$1" "$app/Info.plist" 2>/dev/null)" = "$2" ] || { echo "$1 is not $2"; bad=1; }; }
is UIFileSharingEnabled true
is LSSupportsOpeningDocumentsInPlace true
is GCSupportsGameMode false
is LSSupportsGameMode false
codesign --verify --deep --strict "$app" || bad=1
# Its own number, as its log begins with: which build a log or a picture is from.
number="$(/usr/libexec/PlistBuddy -c "Print :CFBundleVersion" "$app/Info.plist" 2>/dev/null)"
[[ "$number" =~ ^[0-9]{6}\.[0-9]{4}$ ]] || { echo "the build has no number of its own: $number"; bad=1; }
[ $bad = 0 ] && echo "app ok, build $number"
exit $bad

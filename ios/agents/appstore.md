# App Store submission — Tsunami

Source for the iOS app lives in `tsunami/ios/`; site, privacy policy, and support live in `tsunami/ios/site/` and are deployed to **https://tsunami.lucasgelfond.online**.

## Bundle IDs

| Build | Bundle ID | Name on the phone |
|---|---|---|
| App Store (`*-AppStore`) | `online.lucasgelfond.tsunami` | Tsunami |
| Personal (`Debug`, `Release`) | `online.lucasgelfond.tsunami.dev` | Tsunami Dev |
| App Review recording (`dev/review.sh`) | `online.lucasgelfond.tsunami.review` | Tsunami |

Apple does not allow changing the bundle ID of an App Store Connect record once a build has been uploaded. The old record (`6846916554`, `online.lucasgelfond.ristretto`, last build `261224.1413`) is to be withdrawn from review and replaced by a new record for `online.lucasgelfond.tsunami`: copy over the App Privacy ("Data Not Collected") and 16+ Age Rating answers, listing and screenshots, then upload a new build.

## Build & pre-submission checklist

- [x] App Store configurations: `Debug-AppStore` / `Release-AppStore`, scheme `Tsunami-AppStore`, Swift condition `APP_STORE`
- [x] Display name (`CFBundleDisplayName`): **Tsunami**
- [x] Unified **B1 Tapered Wall** dot-matrix wave icons (`AppIcon-1024.png` light monochrome, Dark, Tinted) + SF Pro typography throughout
- [x] Privacy manifest (`client/Tsunami/PrivacyInfo.xcprivacy`): UserDefaults, file timestamps, disk space, boot time; `NSPrivacyTracking = false`, no collected data
- [x] Acknowledgments (`client/Tsunami/Settings.bundle`): Magnitude (Apache 2.0), llama.cpp/ggml (MIT), lobe-icons (MIT), and linked Rust crates. Regenerate after `bridge/Cargo.lock` changes with `python3 dev/acknowledgements.py`
- [x] Device cap: `iphone-performance-gaming-tier` (iPhone 15 Pro and later), iOS 18.0+, portrait only, `GCSupportsGameMode = false` / `LSSupportsGameMode = false`
- [x] Store build strips debug switches (`TSUNAMI_*`), local network API, Kernel Lab, ANE probe, R2 mirror, and Files app sharing
- [x] Site, support, and privacy policy live at:
  - Marketing URL: `https://tsunami.lucasgelfond.online`
  - Support URL: `https://tsunami.lucasgelfond.online/support/`
  - Privacy Policy URL: `https://tsunami.lucasgelfond.online/privacy/`
- [x] Build store engine (`TSUNAMI_STORE=1 ./build-engine.sh`) before archiving
- [ ] Withdraw the old record (`6846916554`) from review and create the new one for `online.lucasgelfond.tsunami`
- [ ] Archive `Tsunami-AppStore` (`Release-AppStore`) and upload it to the new record
- [x] Capture fresh 6.9" (`1320×2868`) Tsunami screenshots (`appstore/screenshots/01..10`) and on-device App Review demo video (`.build/review-recording/review.mp4`)

## Listing copy (Tsunami)

- **Name**: Tsunami *(or `Tsunami - local AI` if `Tsunami` is taken)*
- **Subtitle**: Private AI on your iPhone
- **Keywords**: `local,llm,offline,chat,private,on device,open models,gguf,assistant,qwen`
- **Category**: Productivity
- **Price**: Free (174 countries; excluding Mainland China)
- **Age Rating**: 16+
- **App Privacy**: Data Not Collected
- **Description**:

  Tsunami runs open AI models directly on your iPhone. Your chats stay on your phone, and once a model is downloaded you can chat without a connection.

  Tsunami measures your iPhone first, then estimates how fast each model will run before you download it. Pick a recommended model or search Hugging Face for another.

  Choose how much context, memory and precision each model gets, and watch its speed and memory change as you do. Save your settings as profiles.

  Models can search the web, read pages, run JavaScript, and write files you can open, share or play, like small web pages and games. You choose which tools ask first.

  Needs an iPhone 15 Pro or later. Models are 1 GB or larger. Web search, reading pages and finding new models need a connection.

## What's New (if updating existing record)

- Rebranded to Tsunami with a new dotted-wave icon and refined SF Pro typography.
- Make and play: models can write web pages and small games, and Play runs them full screen. Saved pages are test-run first so errors go back to the model to fix, and loaded libraries are cached for offline play.
- Queue follow-up messages while a reply is streaming and they send automatically when the turn finishes.
- Opens directly to a fresh chat on launch, with smoother iOS keyboard swipe-to-dismiss.
- Storage screen to inspect and clear models and caches, plus a context meter ring at the top of each chat.
- Long replies continue seamlessly past 4,096 tokens; large downloads wait for Wi-Fi unless mobile data is enabled in Settings.

## App Review notes

- **Fast model to test**: download **LFM 3 1.7B** (~1 GiB) to test quickly.
- **Play / HTML5 artifacts (guideline 4.7)**: pages and games written by a model are HTML/JS rendered inside a sandboxed `WKWebView` on an isolated origin. They cannot access the app, its files, or the local network; no executable code for the app itself is downloaded. To try it: ask `"Make a small three.js game in one HTML file"`, then tap **Play**.
- **No sign-in required**: all inference runs locally on-device.

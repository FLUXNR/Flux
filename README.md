<p align="center"><img src="docs/hero.png" alt="Flux: smoother console games on your Mac. A motion path with generated frames filling the gaps between real ones." width="100%"></p>

<h1 align="center">Your console plays at 30. Your Mac can show more.</h1>

<p align="center">
Flux takes the picture from your capture card and creates new frames between the real ones, live, while you play.<br>
Free, open source and built for Apple silicon.
</p>

<p align="center">
<a href="https://github.com/FLUXNR/Flux/releases"><b>Download the beta</b></a> &nbsp;·&nbsp;
<a href="#get-started">Get started</a> &nbsp;·&nbsp;
<a href="#good-to-know">Good to know</a> &nbsp;·&nbsp;
<a href="https://buymeacoffee.com/fluxNR">Buy me a coffee</a>
</p>

---

Plenty of big console games run at 30 fps, while a MacBook Pro display can refresh 120 times a second. Most of those refreshes just repeat the same picture. Flux fills them with new frames, so camera pans and driving look smoother.

If you've been looking for a **Mac alternative to Veyra**, this is one: a native Swift and Metal app, with no Windows PC or Nvidia card needed.

## What you get

**Frame generation, live.** Choose 2×, 3× or 4×, an evenly paced 40 fps mode, or let Auto match your display.

**Your choice of feel.** *Ultra* and *Low lag* predict the next frame to keep delay down. *Smooth* waits for the next real frame, for cleaner motion.

**Direct mode.** Press `C` to skip frame generation and show each frame as soon as it arrives. It runs at 1080p, 1440p or 4K if your card and console support it.

**A steadier HUD.** Flux looks for maps and on-screen text and shows the real pixels there. You can draw your own protected zones too, and there's a preset for the GTA 6 map and compass.

**Clips and screenshots.** Record in HEVC with the generated frames included, or press `B` to save up to the last two minutes.

**Better colour.** Fix the washed-out look many capture feeds have, then adjust contrast and saturation.

**Private.** There's no account, no telemetry and no network code in the app.

## How well does it work?

Measured on an M1 Pro MacBook Pro with an Elgato 4K S, playing at 1080p in Auto and Ultra:

| Game | Shown by Flux |
|---|---|
| about 30 fps | **about 73 fps** (between 54 and 82) |

That's from a short development test. 120 fps is the target on a 120 Hz display, and it isn't there yet on this Mac. If you have a newer chip, please [share your numbers](https://github.com/FLUXNR/Flux/issues).

## Get started

**You need**

- A Mac with Apple silicon, on macOS 26 or later
- A capture card that macOS sees as a camera. Flux is tested with the Elgato 4K S; others should work but are untested.
- A console. Flux is tested with an Xbox Series S.
- Ideally a 120 Hz display

**Install**

1. Download `Flux.zip` from [Releases](https://github.com/FLUXNR/Flux/releases), unzip it and move Flux to Applications.
2. Open Flux. macOS will block it, because this beta isn't notarised by Apple yet.
3. Go to **System Settings → Privacy & Security**, scroll down to Security and choose **Open Anyway**. Only do this for apps you trust. [Apple explains the risk here](https://support.apple.com/guide/mac-help/open-a-mac-app-from-an-unknown-developer-mh40616/mac).
4. Allow camera and microphone access. That's how macOS shares the capture card's picture and sound.

**Set up your console:** 60 Hz output, with HDR and VRR off. Start at 1080p.

<details>
<summary><b>Build it yourself</b></summary>

With Xcode 26 or its command line tools installed:

```bash
git clone https://github.com/FLUXNR/Flux.git
cd Flux
bash build.sh
open Flux.app
```

</details>

## Shortcuts

| Key | Does | Key | Does |
|---|---|---|---|
| `C` | Direct or frame gen | `B` | Save instant replay |
| `G` | Change frame gen mode | `S` | Stats |
| `F` | Full screen | `H` | Hide controls |
| `A` | Fit, fill or stretch | `,` | Settings |
| `R` | Record | `?` | Help |
| `P` | Screenshot | `Esc` | Close or leave full screen |

## Good to know

This is an early beta made by one person. Before you download it:

- **It looks smoother, but doesn't respond faster.** The game still reads your controller at its own frame rate, and frame generation adds some delay. Use Direct mode for competitive games.
- **Fast motion can show artifacts,** such as smearing around moving edges. The Strict setting reduces them by showing more real frames.
- **It doesn't upscale.** You get the resolution your capture card sends.
- **The GTA 6 map preset is on by default.** For other games, turn off *Map & compass* in Settings → Advanced.
- **Sound can run slightly behind the picture** in frame gen modes.
- HDR, VRR and Intel Macs aren't supported.

Found a bug? [Open an issue](https://github.com/FLUXNR/Flux/issues) with your Mac, capture card and console. The log at `~/Library/Logs/Flux/app.log` helps a lot.

## How it works

Flux compares the last two frames on the GPU to work out where everything moved. It then builds the frames in between, or the next one, by moving the picture along those paths. Where the motion can't be trusted, it shows the real frame instead. The default engine is written in Metal and uses no AI model.

## Credits

The motion engine is Flux's own code. It re-implements ideas from [AMD FidelityFX / FSR 3](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK) and [RIFE](https://github.com/hzwer/ECCV2022-RIFE), and a sub-pixel matching method published by Shimizu and Okutomi. Thank you to all of them.

Flux is an independent project. It isn't affiliated with or endorsed by Veyra, f.lux, Microsoft, Xbox, Elgato, AMD, Apple or Rockstar Games. Their names belong to their owners.

Licensed under [GPL-3.0](LICENSE).

---

<h2 align="center">Like it? Buy me a coffee</h2>

<p align="center">
Flux is free, and every feature stays unlocked whether you donate or not.<br>
If it makes your games nicer to play, a coffee helps me keep working on it.
</p>

<p align="center">
<a href="https://buymeacoffee.com/fluxNR"><img src="https://img.shields.io/badge/Buy%20me%20a%20coffee-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=black" alt="Buy me a coffee" height="44"></a>
</p>

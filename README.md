<p align="center"><img src="docs/icon.png" width="128" alt=""></p>
<h1 align="center">Flux</h1>
<p align="center">Makes 30 fps console games look smoother on your Mac.</p>

<p align="center">
<a href="https://github.com/FLUXNR/Flux/releases/latest/download/Flux.dmg"><img src="https://img.shields.io/badge/Download_for_Mac-1f6feb?style=for-the-badge&logo=apple&logoColor=white" height="44" alt="Download Flux for Mac"></a>
</p>
<p align="center"><sub>Free. Needs an Apple silicon Mac with macOS 26 or later, and a capture card.</sub></p>

<p align="center"><img src="docs/gta-demo.webp" width="880" alt="Driving through the city in GTA 6. The left half is 30 fps and moves in steps. The right half is Flux at 120 fps and glides."></p>
<p align="center"><sub>GTA 6 from my Xbox, run through Flux on an M1 Pro. Slowed to half speed so you can see the difference.</sub></p>

I play on an Xbox Series S through a capture card, on my MacBook. A lot of games run at 30 fps, and my MacBook Pro's screen can do 120. Flux fills the gap by making extra frames while you play.

On Windows you'd use Veyra for this. Flux is an alternative for the Mac.

## Install

1. [Download Flux.dmg](https://github.com/FLUXNR/Flux/releases/latest/download/Flux.dmg) and open it.
2. Drag Flux into Applications, then open it. macOS will block it the first time. Click **Done**.
3. Open **System Settings**, go to **Privacy & Security**, scroll down and click **Open Anyway**. Enter your Mac password. The button goes away after about an hour, so if it's missing, open Flux again first.

You only do step 3 once. Apple hasn't checked this app, because that takes a paid developer account. The full source code is on this page, and [Apple explains the warning here](https://support.apple.com/guide/mac-help/open-a-mac-app-from-an-unknown-developer-mh40616/mac).

## Start playing

1. Plug your console into the capture card, and the card into your Mac.
2. Set the console to 1080p at 60 Hz, with HDR and VRR off. On PS5, also turn off HDCP in Settings › System › HDMI, or the picture stays black.
3. Open Flux. Allow the camera and microphone, which is how macOS passes on the picture and sound.
4. Click **Capture card**, then **Use capture card**.
5. Pick **Frame gen**. For fast online games pick **Direct**, which has the lowest delay.

Press `?` in the app to see every shortcut. The most useful ones:

| Key | |
|---|---|
| `C` | Switch between Direct and Frame gen |
| `F` | Full screen |
| `R` | Record a clip |
| `B` | Save the last 30 seconds |
| `S` | Hide or show the frame rate |
| `,` | Settings |

Clips and replays are saved in Movies › Flux.

## How smooth is it?

From short tests at 1080p on my M1 Pro MacBook Pro, with an Elgato 4K S:

| Going in | On screen |
|---|---|
| 30 fps | about 119 fps (100 to 121) |
| 60 fps | about 108 fps (102 to 116) |

Busy scenes can be lower. The box in the corner of the app shows what you're getting. On a 60 Hz screen, like a MacBook Air's, 30 fps games go up to about 60.

## What to expect

- **It looks smoother, but the controls don't get faster.** The game still runs at 30 fps underneath, and making frames adds a little delay.
- **You'll sometimes see smearing** around things that move fast. Setting Artefacts to Strict in Settings › Play helps.
- **The picture isn't upscaled.** You get the resolution your capture card sends.
- **I've only tested an Elgato 4K S and an Xbox.** Other cards that show up as a camera on a Mac should work.

Flux can also play video files, and capture a remote play window from PlayStation, Xbox or a PC. Window capture, PS5 settings and HDR are new and barely tested, so expect bugs.

## If something's wrong

**No picture:** check the HDMI cable is in the card's IN port and close other apps that use the card, like OBS or Elgato's own app. On PS5, check that HDCP is off.

**Colours look grey:** turn HDR off on the console.

**No sound:** choose your capture card in Settings › Source › Audio.

**Still stuck?** [Tell me about it](https://github.com/FLUXNR/Flux/issues/new). Say which Mac, capture card and console you have.

## For developers

Flux is written in Swift and Metal, with no other libraries. With Xcode 26 installed:

```bash
git clone https://github.com/FLUXNR/Flux.git
cd Flux
bash build.sh
```

<p align="center"><img src="docs/how-it-works.png" width="560" alt="A moving ball. Between each pair of real frames, Flux adds three generated ones."></p>

The motion code is in [MetalInterpolator.swift](Sources/Flux/MetalInterpolator.swift). It uses ideas from [AMD's FSR 3](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK) and [RIFE](https://github.com/hzwer/ECCV2022-RIFE), rewritten for Metal. Flux doesn't collect anything or connect to the internet by itself.

The licence is [GPL-3.0](LICENSE). Flux isn't connected to Veyra, f.lux, Rockstar Games, Microsoft, Sony, Elgato, AMD or Apple.

## Buy me a coffee

Flux is free, and nothing is locked. If you like it, a star helps other people find it, and a coffee helps me keep working on it.

<a href="https://buymeacoffee.com/fluxNR"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=black" height="44" alt="Buy me a coffee"></a>

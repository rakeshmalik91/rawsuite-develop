# TODO list

---

* Pick feature, enhancements, fixes from here.
* Only for AGENTS: Do not add any new details here. only use this for checking/unchecking the TODO list. Or any correction, if required

---

### 02-01-2027

- [x] Save baked preview (only when ai is involved) in common cache in user home for quick preview on next launch/navigation. and clean up old ones periodically.
- [x] create an elaborate plan for moving all common modules, icon assets & test data to rawsuite-base repo: [migration plan](plans/2027-01-02-rawsuite-base-migration-plan.md)
  - [ ] review the doc, make necessary changes and implement
  - [ ] clean up source history and remote LFS objects for migrated LFS files after cutover
  - [ ] move shared build/test/package/source-archive scripts to rawsuite-base and keep thin repo wrappers
  - [ ] unify GitHub CI/release workflows through pinned reusable workflows with per-product release profiles
- [ ] implement --> docs\plans\2026-12-30-ai-mask-models-evaluation-plan.md
- [ ] to check Mariegold, DepthFM for depth calculation too. (mention as diffusion model in dropdowns)
- [ ] add denoise/sharpen/upscale/depth/subject-detection/ai-select benchmark for all models on a full 61MP image

### 22-12-2026

- [x] Pick app (ensure bugs dont exist in develop app too): 
	- [x] BUG: To disable Open in RawSuite-Develop buttons for files not supported by RawSuite-Develop app
	- [x] BUG: after export, the folder doesnt refresh properly, image is visible in thumbnail list, but not able to navigate to it
	- [x] BUG: on refresh by F5, navigates to first image. try keeping same selection, unless selected file is missing
	- [x] procreate file support added. but it should show actual dimensions instead of quick look image dimensions. export should also render full resolution instead of quick look. add tests also using resources/test-images/Deer.procreate
	- [x] Allow selecting multiple photos and trigger multi-compare
- [x] Develop app:
  - [x] BUG: copy/paste settings isnt copying denoise/sharpen. verify everything being copied

### 19-12-2026

- [x] make app hostabable on a local network that shares the app screen in fullscreen mode, to be accessible from ipad like touch devices from browser. i.e. app windowed mode will be visible on desktop as it is and fullscreen mode will be share over local network.
- [x] make fullscreen Controls panel configurable on settings menu (which buttons to show from an extended list, keep current list default, shape: horizontal list or circular). add a seperate tab in settings for it.
- [x] in compare mode, make set of layers configurable on left side. default to no layers applied. add a layers small floating multiselect dropdown over left image
- [x] when in brush mode for masks use Ctrl+Scroll for brush size control
- [x] Pick & Develop app: 
  - [x] have logs for each launch in seperate files. retain last 10 files
  - [x] BUG: crashed, to check why. keep crash & freeze logs in seperate folders
- [x] show mask overlay, focus point, peak etc on both sides for compare mode, not just right side
- [x] BUG: in fullscreen mode when Controls is collpased, clicking only on the arrow expands it, allow from whele box. verify similar behaviour in other fullscreen mode collapsed panels.
- [x] both Pick & Develop app: replace all icons with proper vector icons instead of emoji or ascii characters. place the vectors in resources
- [x] make all full screen Control buttons icon only, no text, no shortcuts. show the shortcuts only on hover for all buttons.

### 16-12-2026

- [x] BUG: shows portrait images in landscape orientation 
- [x] Pick & Develop app:
  - [x] Allow dragging thumbnails from filmstrip and drop anywhere outside the app (e.g. on file explorer, desktop, browser etc.). dragging on explorer or desktop should copy the file. (to be implemented with cross-platform support)
  - [x] BUG: sometimes, after opening the app, while navingating to last opened image, it is scrolling multiple times to reach the image
  - [x] add support for all these file types on both apps: D:\Projects\rawsuite-pick\docs\references. develop app doesnt require video & vector graphics. remove the sample.* files in D:\Projects\rawsuite-pick\resources\test-images. find real example for all types and add tests for them.

### 13-12-2026

- [x] EXIF data section is too long for RAW images, try grouping things into collapsable area in it
- [x] if export modal is open and upscale is already on, show some red note to highlight it
- [x] disable the button if the image is already over allow upscale limit instead of showing error after all denoise/sharpen etc
- [x] when a ai denoise/sharpen layer is newly added, add it above Base Develop layer by default

### 11-12-2026

- [x] Develop app:
  - [x] review docs\benchmarks\2026-12-07-ai-models-benchmark.md and improve and implement. then create new benchmarks (organize older benchmarks datewise, keep jpg/arw in lfs)
  - [x] batch export (Ctrl+Shift+E & right panel & thumbnail context menu)
    - [x] with checkbox for whether to overwrite existing files or add a suffix to resolve conflict
    - [x] export in parallel but, do any ai denoise/sharpen sequentially
    - [x] requires thumbnail list to support select multiple with Ctrl/Shift & select all (Ctrl+A) 
  - [x] Show complete EXIF/metadata above Crop section. collapsed by default.
  - [x] Cage transform with interactive visual warp/shear/scale/... (as part of crop)
- [x] Pick & Develop app: 
  - [x] If app is closed during an export, ask whether to cancel or abort or complete & exit
  - [x] make any file replace/overwrite operation to move older file to trash and save the new one
  - [x] rewrite the readme.md. keep only overview+logo, key features (make it compact), screenshots, dependencies, build and test, quick start, docs, authors, license
- [x] only Pick app: Add open in GIMP button too. (verify these open in buttons dont render in right panel or context menus, when apps are not integrated/found)
- [x] Pick & Starstacker app: replicate run-tests.bat, zip-source.bat from Develop app

- [x] setup and update (all 3 apps Pick, Develop & StarStacker)
  - [x] add windows msi to release
  - [x] configurable file type association/disassociation from settings and msi
  - [x] configurable windows file content menu item "View in RawSuite: Pick", "Edit in RawSuite: Develop" association/disassociation from settings and msi
  - [x] automatic/manual software update system and toggle to disable automatic update
  - [x] add a param in release bat scripts to remove all older releases (default: false and ask for confirmation with release names before delete)

- [x] image upscale AI in develop app (just one model. to have upper limits for it, to not create too much overhead)

- [ ] linux/macos support
  - [x] create plan doc 
  - [x] implement & add ci
  - [ ] create linux/macos release

### 06-12-2026
- [x] SCUNet-GAN seems best for 6000x4000 low light, but taking >10 min for export. to check if can be improved - SCUNet-GAN with DirectML (allow_directml = true) and confirmed it crashes inside DirectML (STATUS_ACCESS_VIOLATION / 0xc0000005), so CPU execution remains required - TO CHECK WHY
- [x] sharpen models are blurring more than sharpening when tried on very low resolution (i.e. a very zoomed area of an image. tested with resources\sharpen-test\DSC09729.ARW, simple non ai sharpen working better though)
- [x] To check what is usual standard for populating in exif/metadata regarding which software was used to develop, what edits were done on it etc, and implement same here
- [x] make whether to use GPU or not configurable in settings for denoise/sharpen ai
- [x] in develop app, in export modal, enter doesnt start export. check all modals across both Pick and Develop app for such issues. any delete modal should have both Enter and D mapped

### 04-12-2026

- [x] for both apps (Pick and Develop):
  - [x] ensure select the file in windows explorer after "Open containing folder"
  - [x] ensure support for Ctrl+C to copy active file and paste on windows file explorer
  - [x] add support for dragging thumbnail out of thumbnail list and drop to windows file explorer
  - [x] middle click to close a tab
- [x] ai denoise/sharpen
  - [x] make the denoise/sharpen sliders such that half of the slider is 0-100, rest of it is 100-2000 or 100-500 marked in red.
  - [x] for denoise:SCUNet-GAN & sharpen:fast-deconvolution default and first one in the dropdown list
  - [x] BUG: enable AI Denoise & Sharpen, then disable AI sharpen only. now AI sharpen preview doesnt cache, it generates preview everytime i change the denoise strength
  - [x] ensure all model licenses are attached (add it to agent.md too)
  - [x] denoise export looks way darker than preview (resources\denoise-test\DSC03465_RSD_SCUNetGAN_100.jpg, resources\denoise-test\DSC03465_RSD_LVME_500.jpg)
  - [x] ability to control mask opacity specific to denoise or sharpen (e.g. denoise to applied on subject 100% but on background 50%)
- [ ] to find exact expencted behaviour of exposure, shadow, highlights, blacks, vibrance, texture, clarity, structure etc and fix them - TO BE REVISITED
  - [x] shadow is changing very well lighted area as well, even sky (resources\edit-test\DSC08993.ARW)
  - [x] Exposure is working more like brightness. exposure should be more like a mixture of brightness and contrast
- [x] ability to control global mask opacity
- [x] from settings, associate image file context menu item "Edit with RawSuite Develop"
- [x] auto mode for denoise and sharpen
  - [x] create doc
  - [x] implement
- [ ] BUG: App froze on launch --- NOT REPRODUCED AGAIN

### 01-12-2026

- [x] Add Github Copilot Fusion to co-author in about section of all 3 apps
- [x] masking enhancements
  - [x] when multiple masks are checked, show overlay for all of them
  - [x] use green overlay for all the checked masks and red for only the one selected by highlighting the mask name button
  - [x] stop ai select mode automatically, once a selection is done
  - [x] masking brush confiugs/sliders are showwing up for every mask, but changes togather. having just one should be enough. layout:  Detect Subject, Detect Sky, Detect Background  (add tooltip for these buttons) -> New Brush -> Mask, AI Select (add tooltip for these buttons) -> Brush Mask Sliders and buttons (in a collapsable section) -> Show Overlays Checkbox
  - [x] move mask Delete button beside the maks name
  - [x] when AI Select is activated, make the button blue
  - [x] ensure all edit operations apply on all masks that are checked only. 
  - [x] if 2 checked masks have different value for any setting, disable that setting, until there is no conflict
  - [x] add a button to unselect all masks, to apply edits to whole image, instead of specific masks
  - [x] edits on whole image and masks should work togather. not override. e.g. whole image brightness +50 & on mask-1 +50, means Mask-1 has effective +100 brightness
- [x] left panel > right click menu of folder > add "open folder in explorer"
- [x] BUG: thumbnail list > open containing folder -> always leading to Documents folder
- [x] BUG: enabling peak is affecting histogram, possibly th green color of peak is calculated for histoggram too. Verify same issue for mask ovverlays, focus pointetc as well 
- [x] improve the docs for sharpen and denoise ai

### 30-11-2026

- [x] in fullscreen mode, keep the inspector open by default
- [x] crop mode bugs:
    - [x] when crop box transforms or resets, make viewport to fit only the cropped section with some gap on every side
    - [x] when rotate/shear is applied, make the crop box fit the image, so that no part outside the image remains in the crop box. add a toggle to control it
    - [x] holding mouse middle button and dragging should drag the view. unline left button it should do the same if dragged over the cropped section too
    - [x] show reset crop as "Reset Crop" in history. (verify same for any reset operation in history)

### 28-11-2026

- [x] photo edit settings: 
  - [x] shadow and blacks is increasing lights part too much, doesnt feel very different from exposure
  - [x] texture, structure, grain, vignette
  - [x] transform (freehand scale, shear etc)
  - [x] improve crop and rotate ui for usability and bugfixes
    - [x] crop centre is using original image centre
    - [x] compare mode should apply any crop/transform on before to (should make it configurable or have both with/without crop/transform, both might be useful)
    - [x] cropped image exported the whole image instead of cropped version (are we even exporting edited photo???)
- [x] export should save the edited version of full resolution of ARW
- [x] persist export window parameters (both apps)
- [x] persist original image exif/metadata to exported image (both apps)

- [x] ai based denoise: [doc](plans/2026-11-27-ai-denoise-plan.md)
  - [x] improve the docs
  - [x] check what can be done with minimal/no training, we dont have a lot of data to train on
  - [x] implement
- [x] ai based sharpen: [doc](plans/2026-11-27-ai-sharpen-plan.md)
  - [x] improve the docs
  - [x] check what can be done with minimal/no training, we dont have a lot of data to train on
  - [x] implement
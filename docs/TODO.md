# TODO list

---

* Pick feature, enhancements, fixes from here.
* Only for AGENTS: Do not add any new details here. only use this for checking/unchecking the TODO list. Or any correction, if required

---

### 01-12-2026

- [x] Add Github Copilot Fusion to co-author in about section of all 3 apps
- [ ] masking enhancements
  - [ ] when multiple masks are checked, show overlay for all of them
  - [ ] use green overlay for all the checked masks and red for only the one selected by highlighting the mask name button
  - [ ] stop ai select mode automatically, once a selection is done
  - [ ] masking brush confiugs/sliders are showwing up for every mask, but changes togather. having just one should be enough. layout: 
  Detect Subject, Detect Sky, Detect Background  (add tooltip for these buttons)
  New Brush Mask, AI Select (add tooltip for these buttons)
  Brush Mask Sliders and buttons (in a collapsable section)
  Show Overlays Checkbox
  - [ ] move mask Delete button beside the maks name
  - [ ] when AI Select is activated, make the button blue
  - [ ] ensure all edit operations apply on all masks that are checked only. 
  - [ ] if 2 checked masks have different value for any setting, disable that setting, until there is no conflict
  - [ ] add a button to unselect all masks, to apply edits to whole image, instead of specific masks
  - [ ] edits on whole image and masks should work togather. not override. e.g. whole image brightness +50 & on mask-1 +50, means Mask-1 has effective +100 brightness
- [ ] left panel > right click menu of folder > add "open folder in explorer"
- [ ] BUG: thumbnail list > open containing folder -> always leading to Documents folder
- [ ] BUG: enabling peak is affecting histogram, possibly th green color of peak is calculated for histoggram too. Verify same issue for mask ovverlays, focus pointetc as well 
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
- [ ] ai based sharpen: [doc](plans/2026-11-27-ai-sharpen-plan.md)
  - [x] improve the docs
  - [x] check what can be done with minimal/no training, we dont have a lot of data to train on
  - [ ] implement
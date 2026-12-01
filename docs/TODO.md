# TODO list

---

* Pick feature, enhancements, fixes from here.
* Only for AGENTS: Do not add any new details here. only use this for checking/unchecking the TODO list. Or any correction, if required

---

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

- [ ] ai based denoise: [doc](plans/2026-11-27-ai-denoise-plan.md)
  - [ ] improve the docs
  - [ ] check what can be done with minimal/no training, we dont have a lot of data to train on
  - [ ] implement
- [ ] ai based sharpen: [doc](plans/2026-11-27-ai-sharpen-plan.md)
  - [ ] improve the docs
  - [ ] check what can be done with minimal/no training, we dont have a lot of data to train on
  - [ ] implement
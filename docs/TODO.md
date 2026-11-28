# TODO list

---

* Pick feature, enhancements, fixes from here.
* Only for AGENTS: Do not add any new details here. only use this for checking/unchecking the TODO list. Or any correction, if required

---

### 28-11-2026

- [ ] photo edit settings: 
  - [ ] shadow and blacks is increasing lights part too much, doesnt feel very different from exposure
  - [ ] texture, structure, grain, vignette
  - [ ] transform (freehand scale, shear etc)
  - [ ] improve crop and rotate ui for usability and bugfixes 
    - [ ] crop centre is using original image centre
    - [ ] compare mode should apply any crop/transform on before to (should make it configurable or have both with/without crop/transform, both might be useful)
    - [ ] cropped image exported the whole image instead of cropped version (are we even exporting edited photo???)
- [ ] export should save the edited version of full resolution of ARW
- [x] persist export window parameters (both apps)
- [x] persist original image exif/metadata to exported image (both apps)

- [ ] ai based denoise: [doc](plans/2026-11-27-ai-denoise-plan.md)
  - [ ] improve the docs
  - [ ] check what can be done with minimal training, we dont have a lot of data to train on
  - [ ] implement
- [ ] ai based sharpen: [doc](plans/2026-11-27-ai-sharpen-plan.md)
  - [ ] improve the docs
  - [ ] check what can be done with minimal training, we dont have a lot of data to train on
  - [ ] implement
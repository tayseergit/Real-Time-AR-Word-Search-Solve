## T1

- AI assistance: reviewed the existing video loop and preprocessing, then added
  named preprocessing settings, live debug trackbars, a T1 level option, and
  debug snapshot output.
- Accepted: separate settings and UI controls from image processing; retain the
  existing `preprocess` function signature and normal snapshot behavior.
- Rejected: adding empty T2-T5 modules before their algorithms exist.
- AI assistance: added a manual image comparison tool with filter, threshold and
  synthetic noise controls, visual panels, processing time, PSNR, and saved
  selected results. The existing camera preprocessing calls the same processing
  code used by the comparison tool.
- AI assistance: added synthetic motion blur controls and a batch comparison
  that records filter time, full processing time and PSNR across the same images
  and settings in a CSV file.
- AI assistance: added an option to load the most recently saved manual T1
  settings when starting the live camera test.

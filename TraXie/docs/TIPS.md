# TraXie Tips

## Core Workflow

TraXie tracks objects through video by guiding a model with simple clicks. On an easy frame, left-click inside the object and right-click the background; the model builds a mask from those hints. When it looks right, press Enter to propagate it forward, backward, or both — the tracker fills nearby frames automatically.

The mask will drift at the hard moments (occlusions, fast turns, shape changes). Stop, correct that bad frame with a few fresh clicks, then propagate again. Commit clean masks to permanent memory with C so later passes have trusted references. Work in passes — forward, review, fix, optionally backward — and let the model do the heavy lifting between your corrections.

## Controls

The mouse is for segmentation corrections, while the keyboard is for fast review and propagation.

- Left click marks foreground. Use it on object regions that are missing from the mask.
- Right click marks background. Use it where the mask spills onto something that is not the object.
- Number keys or the object spinbox change the active object. Use this when tracking multiple objects. If the number keys do not appear to work, check that the correct number of objects was created when the video was loaded.
- Left and right arrows move one frame at a time. Use this for careful inspection around difficult moments, such as fast motion, contact between objects, or occlusion.
- Shift plus left or right moves by 10 frames. Use this to scan through the video quickly while still staying close enough to notice tracking drift.
- Alt or Option plus left or right jumps to the start or end. Use this when you want to quickly check whether the object remains good at the beginning or end of the clip.
- Enter propagates using the selected propagation mode. Use this for the normal workflow after choosing forward, backward, or both in the UI.
- F propagates forward and B propagates backward. Use these shortcuts when you know exactly which direction you want, regardless of the currently selected mode.
- C commits the current frame to permanent memory. Use it only after the mask is accurate, because permanent memory is treated as trusted information by later propagation.
- Ctrl+Z undoes the last click. Use it immediately after a bad correction instead of adding more clicks to compensate.
- Space held down grabs the canvas so you can drag to pan. Use it to move the view without reaching for the mouse wheel.
- Shift+Space resets zoom and recenters the video. Use it when you have zoomed in and want to see the whole frame again.
- Mouse wheel zooms and middle-drag pans the canvas. Use these when inspecting small objects, thin structures, or edges where the mask needs to be precise.

## Memory

Memory is how the tracker remembers what the object looks like. Good memory makes propagation stable; bad memory can make the model repeat mistakes. The safest rule is simple: commit clean frames, avoid committing questionable frames, and reset non-permanent memory when propagation starts behaving strangely.

- Permanent memory is the trusted memory bank. Frames enter permanent memory when you press C, and the first frame used by the tracker is also committed automatically. Use permanent memory for clean, representative frames where the object boundary is correct.
- Working memory is short-term memory from recent propagation. It helps the model stay consistent across nearby frames. Use more working memory for fast motion, deformation, or short occlusions; use less if GPU memory is tight.
- Long-term memory is compressed memory for longer videos. It helps the tracker remember older object appearances without storing every frame in full detail. It is most useful for long videos, repeated occlusions, or objects that leave and re-enter the scene.
- Permanent memory size shows how much trusted memory has been committed. A larger number means you have more keyframes guiding the model. More is not always better if some committed masks are wrong.
- Working memory size shows how much recent temporary memory is active. If this fills up quickly, the tracker is keeping many recent frames. That can improve local consistency but can also use more GPU memory.
- Long-term memory size shows how much compressed long-range memory is active. If it approaches the maximum, the tracker is storing many long-video cues. Increase the limit for difficult long videos, or decrease it if memory usage is too high.
- Memory frame every controls how often propagation saves frames into memory. A smaller value stores memory more often, which can improve detail and reduce drift but is slower and uses more memory. A larger value is faster and lighter but may drift more between saved frames.
- Min working memory frames is the minimum number of recent frames to keep. Increase it when nearby frames depend heavily on recent context. Keep it lower for short or simple clips.
- Max working memory frames is the cap for recent memory. Increase it for complex motion or objects that change shape quickly. Decrease it if GPU memory usage is high or propagation slows down.
- Max long-term memory size limits the compressed long-term memory. Increase it for long clips with reappearing objects. Decrease it if the GPU memory gauge gets too high.
- Reset non-permanent memory clears working and long-term memory but keeps permanent memory. Use this when propagation starts drifting but your committed keyframes are still good.
- Reset all memory clears everything, including committed permanent memory. Use this only when you committed bad masks or want to restart the tracking memory from scratch.
- Do not commit bad masks. A bad normal frame can often be fixed by correcting and propagating again, but a bad committed frame can repeatedly pull future masks in the wrong direction.

## Visualizations

Visualizations are the files TraXie saves so you can inspect masks, overlays, or layered outputs outside the app. Some visualization modes use soft masks during propagation, so the output quality can depend on when the frame was saved.

- Soft masks are saved for propagated frames, not manually interacted frames. If you need soft masks for the whole clip, run propagation across the full range after your keyframes are corrected.
- Layered and RGBA visualizations look better during propagation. During propagation, the model has access to soft mask probabilities, which produce smoother edges than hard label masks.
- Use save visualization mode carefully. Choose propagation-only when you only want high-quality propagated visualizations. Choose broader saving modes when you need records of manual edits too.
- The layered visualization inserts an RGBA layer between foreground and background. Use Import Layer when you want to preview or export the object composited over a custom layer.
- Export as video uses visualizations already saved on disk. If Save Overlay is off, there may be nothing for the video exporter to assemble.
- Object boxes are an on-screen overlay. Toggle the box icon next to Active to turn all boxes off, or use the per-row box buttons in the object list to show or hide a single object's box.

## Exporting And Importing

Exporting turns the current workspace into files you can use in other tools. Use H5 when you want a complete tracking archive that can be restored later; use masks or video exports when another program needs image sequences or previews.

- Exported binary masks are useful for tools that expect hard object regions. Use these for downstream editing, measurement, or inpainting workflows that do not need soft edges.
- Exported soft masks preserve confidence at the edge of the object. Use these when another tool can benefit from smoother boundaries or alpha-like transitions.
- Inpainting often prefers over-segmentation over under-segmentation. If removing an object, a slightly larger mask is usually safer than a mask that leaves object fragments behind. Increase dilation when needed.
- Export H5 saves label masks, object metadata, bounding boxes, square centers, and mask centroids to a single `tracking_data.h5` archive. Use this when you want to preserve both masks and tracking measurements.
- The H5 tracks table can be loaded in Python with `pd.DataFrame(h5py.File(path)['tracks'][:])`. Use this if you want the exported geometry as a pandas DataFrame for analysis.
- Import H5 restores a previous `tracking_data.h5` archive into the current workspace. Use this after reopening the source video or when continuing work from an exported archive.
- After export, workspace scratch can be cleaned. To resume later, reload the same source video into a fresh workspace, then use Import H5 to restore the saved masks and metadata.

## Troubleshooting

Most tracking problems come from bad seed masks, bad memory, or objects changing appearance faster than the current propagation settings can handle. Fix the earliest bad frame, then propagate again from that corrected point.

- If the mask leaks into the background, add background clicks where the leak starts. Then propagate again from the corrected frame.
- If the mask misses part of the object, add foreground clicks on the missing area. Commit the frame only if the full object boundary is accurate.
- If propagation gets worse over time, reset non-permanent memory and propagate again from a good committed frame. This keeps trusted keyframes while removing bad temporary memory.
- If everything is wrong after committing a bad frame, reset all memory and rebuild from clean keyframes. Permanent memory is powerful, so bad permanent examples should be removed completely.
- If the app is slow or GPU memory is high, reduce max working memory frames, reduce max long-term memory size, or increase Memory frame every. These changes make tracking lighter but may reduce accuracy.
- If tracking drifts after long occlusions, add a clean correction frame after the object reappears and commit it. This gives the model a new trusted appearance to follow.

Issues and further documentation: hkchengrex/Cutie

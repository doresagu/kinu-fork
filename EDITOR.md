# The plan editor

`plan_editor.html` (in this package) is the touch-first piano
roll for `plan.json`. It is a single self-contained HTML file:
open it in any browser, no server and no account needed. Plans
are loaded and saved as local files (「開く」 / 「保存」).

Gestures (one gesture = one action):

- tap empty space: create a note (snapped, one beat long)
- tap a note: delete it (protected while select-all is on)
- vertical drag: pitch — a piano tone sounds at every semitone
- horizontal swipe: note length (end snaps to the grid,
  overlapping notes on the same pitch are trimmed)
- long-press + drag: move in time, length unchanged
- select-all + drag: move every note together (pitch and time)
- ruler tap: play from that beat (tap again / ■ to stop)

Quantisation (semitone + time grid) is applied on load and is
the first undoable step. The grid width is estimated per song
and can be changed in the 吸着 selector; changing it re-snaps
everything (also undoable). Undo/redo, a free-pitch toggle
(for notes that fall between semitones) and zoom are included.

Playback and drag feedback use embedded Salamander Grand
Piano samples (CC BY 3.0; see THIRD_PARTY_NOTICES.md).

Keyboard operation is also supported. The selected note is the
one you created or dragged last (shown with a white outline),
or step through notes with Enter. With the editor focused:

- ← / →: move the playhead (Shift: one beat)
- Enter / Shift+Enter: select the next / previous note
- ↑ / ↓: pitch of the selected note (Shift: one octave)
- Alt + ← / →: move the selected note in time
- , / .: shorten / lengthen the selected note
- Delete: delete the selected note
- Space: play / stop, Ctrl+Z / Ctrl+Shift+Z: undo / redo

Every keyboard edit is undoable, like a gesture.

A short usage video, `editor_usage_video.mp4`, ships alongside
this package and walks through every gesture above. (The video
predates keyboard support; the gestures it shows are unchanged.)

If the editor does not suit you, ask your own Muse to modify
it — it is a single file, and changing it is part of the kit's
premise.

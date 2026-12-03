# Six-layer placement source fixture

`source.zip` contains stock reference observations, not fitted weights or
placement measurements. The fixture originates in the H=0 SQLite calibration
writer and real BF16 Qwen3.5 oracle capture. Its two rules have disjoint
read-only access and foreign-key world sets, each with two Fit worlds and
one Guard world.

The projector removes repeated registered cursor rows. It does not edit the
tokens or activations of retained histories. It preserves authored semantic
pairs and contrast anchors, and verifies the projected capture with the
normal SQL capture reader. The archive transports that capture, its bound
activation and tokenizer files, and the lexicon needed to regenerate the
tiny source checkpoint. No placement cache enters the test.

To regenerate, run the ignored Rust integration test
`placement::regenerate_six_layer_placement_source` in `postthink_staged`
with `PORTIA_PLACEMENT_WRITE_BUNDLE` set to an absolute destination ZIP path.
Use the same pinned CPU interpreter and lab executable as the normal test.
The regenerator runs the public reference acquisition and validates the
compact result before packing it. Then run
`placement::six_layer_post_capture_places_retained_stages` with the new
archive. That test builds its checkpoint afresh, authenticates the source
and runs both physical fits, both cartridge reloads, and frozen replay.

//! Physical bytes of the WSM synthetic checkpoint tensors.
pub fn encode_bf16_slice(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&value| {
            let word = if value.is_nan() {
                half::bf16::from_bits(0x7fc0)
            } else {
                half::bf16::from_f32(value)
            };
            word.to_le_bytes()
        })
        .collect()
}

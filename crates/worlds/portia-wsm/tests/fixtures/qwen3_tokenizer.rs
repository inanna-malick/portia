//! Byte-level Qwen3 BPE fixture, with the checkpoint's dense ordinary and control rows.
use std::fmt::Write as _;

fn gpt2_byte_to_unicode() -> [char; 256] {
    let mut direct = [false; 256];
    direct[33..=126].fill(true);
    direct[161..=172].fill(true);
    direct[174..=255].fill(true);
    let mut table = ['\0'; 256];
    let mut extra = 0_u32;
    for (b, (&is_direct, dst)) in direct.iter().zip(table.iter_mut()).enumerate() {
        if is_direct {
            *dst = char::from_u32(b as u32).expect("valid latin-1 char");
        } else {
            *dst = char::from_u32(256 + extra).expect("valid BMP char");
            extra += 1;
        }
    }
    table
}

fn qwen3_special_token_piece(token_id: usize) -> Option<&'static str> {
    match token_id {
        151_643 => Some("<|endoftext|>"),
        151_644 => Some("<|im_start|>"),
        151_645 => Some("<|im_end|>"),
        151_646 => Some("<|object_ref_start|>"),
        151_647 => Some("<|object_ref_end|>"),
        151_648 => Some("<|box_start|>"),
        151_649 => Some("<|box_end|>"),
        151_650 => Some("<|quad_start|>"),
        151_651 => Some("<|quad_end|>"),
        151_652 => Some("<|vision_start|>"),
        151_653 => Some("<|vision_end|>"),
        151_654 => Some("<|vision_pad|>"),
        151_655 => Some("<|image_pad|>"),
        151_656 => Some("<|video_pad|>"),
        151_657 => Some("<tool_call>"),
        151_658 => Some("</tool_call>"),
        151_659 => Some("<|fim_prefix|>"),
        151_660 => Some("<|fim_middle|>"),
        151_661 => Some("<|fim_suffix|>"),
        151_662 => Some("<|fim_pad|>"),
        151_663 => Some("<|repo_name|>"),
        151_664 => Some("<|file_sep|>"),
        151_665 => Some("<tool_response>"),
        151_666 => Some("</tool_response>"),
        151_667 => Some("<think>"),
        151_668 => Some("</think>"),
        _ => None,
    }
}

pub fn tokenizer_json(
    vocab_size: usize,
    ordinary_added: &[usize],
    words: &[(usize, &str)],
) -> String {
    let byte_chars = gpt2_byte_to_unicode();
    let mut out = String::with_capacity(3_000_000);
    out.push_str(r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":["#);

    for tid in 151_643..=151_668 {
        let piece = qwen3_special_token_piece(tid).expect("special token piece");
        if tid != 151_643 {
            out.push(',');
        }

        write!(out, r#"{{"id":{tid},"content":"#).unwrap();
        out.push_str(&serde_json::to_string(piece).unwrap());
        let is_special = !ordinary_added.contains(&tid);
        write!(out, r#","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":{is_special}}}"#).unwrap();
    }
    out.push_str(
        r#"],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"post_processor":null,"decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":true,"vocab":{"#,
    );
    for tid in 0..vocab_size {
        if tid > 0 {
            out.push(',');
        }
        if let Some(&byte_ch) = byte_chars.get(tid) {
            let mut tmp = [0_u8; 4];
            let s = byte_ch.encode_utf8(&mut tmp);
            out.push_str(&serde_json::to_string(s).unwrap());
            write!(out, ":{tid}").unwrap();
        } else if let Some(special) = qwen3_special_token_piece(tid).or_else(|| {
            words
                .iter()
                .find(|(id, _)| *id == tid)
                .map(|(_, piece)| *piece)
        }) {
            out.push_str(&serde_json::to_string(special).unwrap());
            write!(out, ":{tid}").unwrap();
        } else {
            write!(out, r#""tok_{tid:06}":{tid}"#).unwrap();
        }
    }
    out.push_str(r#"},"merges":[]}}"#);
    out
}

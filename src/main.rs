use anyhow::{anyhow, Result};
use clap::{Parser, Subcommand};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use hound;
use std::collections::VecDeque;
use std::f32::consts::PI;
use std::io::{self, Read};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const SAMPLE_RATE: u32 = 44_100;
const MARK_FREQ: f32 = 1_000.0;
const SPACE_FREQ: f32 = 2_500.0;
const BIT_MS: u64 = 80;
const PREAMBLE_BITS: usize = 128;
const LEAD_SILENCE_BITS: usize = 12;
const TRAIL_SILENCE_BITS: usize = 12;
const SYNC_WORD: [bool; 16] = [
    true, false, true, false, true, false, true, false, false, true, false, true, false, true,
    false, true,
];
const REPETITIONS: usize = 3;

#[derive(Parser)]
#[command(author, version, about)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    Send {
        #[arg(short, long)]
        text: Option<String>,
    },
    /// Render the transmission to a WAV file instead of playing it.
    SendFile {
        #[arg(short, long)]
        text: Option<String>,
        #[arg(short, long, default_value = "tx.wav")]
        output: String,
    },
    Recv {
        #[arg(long, default_value_t = true)]
        live: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.cmd {
        Command::Send { text } => {
            let payload = read_payload(text)?;
            send_audio_live(payload.as_bytes())?;
        }
        Command::SendFile { text, output } => {
            let payload = read_payload(text)?;
            write_audio_file(payload.as_bytes(), &output)?;
            println!("Wrote transmission to {output}");
        }
        Command::Recv { live } => {
            if live {
                receive_live()?;
            } else {
                let bytes = receive_once()?;
                println!("{}", String::from_utf8_lossy(&bytes));
            }
        }
    }

    Ok(())
}

fn read_payload(text: Option<String>) -> Result<String> {
    Ok(match text {
        Some(t) => t,
        None => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            buf
        }
    })
}

/* ----------------------------- TX ----------------------------- */

fn build_frame_bits(data: &[u8]) -> Vec<bool> {
    let repeated = repetition_encode_bytes(data);

    let mut bits = Vec::new();
    bits.extend(std::iter::repeat(false).take(LEAD_SILENCE_BITS));

    for i in 0..PREAMBLE_BITS {
        bits.push(i % 2 == 0);
    }

    bits.extend_from_slice(&SYNC_WORD);

    let len = data.len() as u16;
    let checksum = checksum(data);

    let mut frame = Vec::new();
    frame.extend_from_slice(&len.to_be_bytes());
    frame.extend_from_slice(&repeated);
    frame.push(checksum);

    for byte in frame {
        for i in (0..8).rev() {
            bits.push(((byte >> i) & 1) == 1);
        }
    }

    bits.extend(std::iter::repeat(false).take(TRAIL_SILENCE_BITS));
    bits
}

fn send_audio_live(data: &[u8]) -> Result<()> {
    let bits = build_frame_bits(data);
    let samples = bits_to_samples(&bits);
    play_samples(&samples)?;
    Ok(())
}

fn write_audio_file(data: &[u8], output: &str) -> Result<()> {
    let bits = build_frame_bits(data);
    let samples = bits_to_samples(&bits);

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };

    let mut writer = hound::WavWriter::create(output, spec)?;
    for s in samples {
        let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        writer.write_sample(v)?;
    }
    writer.finalize()?;
    Ok(())
}

/* ----------------------------- RX ----------------------------- */

fn receive_live() -> Result<()> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .ok_or_else(|| anyhow!("No input device available"))?;

    let config_range = device.default_input_config()?;
    let sample_format = config_range.sample_format();
    let config: cpal::StreamConfig = config_range.into();

    let buffer: Arc<Mutex<VecDeque<f32>>> =
        Arc::new(Mutex::new(VecDeque::with_capacity(SAMPLE_RATE as usize * 30)));
    let buffer_clone = Arc::clone(&buffer);

    let err_fn = |err| eprintln!("input stream error: {err}");

    let stream = match sample_format {
        cpal::SampleFormat::F32 => device.build_input_stream(
            config,
            move |data: &[f32], _| push_input(data, &buffer_clone),
            err_fn,
            None,
        )?,
        cpal::SampleFormat::I16 => device.build_input_stream(
            config,
            move |data: &[i16], _| {
                let converted: Vec<f32> =
                    data.iter().map(|&s| s as f32 / i16::MAX as f32).collect();
                push_input(&converted, &buffer_clone)
            },
            err_fn,
            None,
        )?,
        cpal::SampleFormat::U16 => device.build_input_stream(
            config,
            move |data: &[u16], _| {
                let converted: Vec<f32> = data
                    .iter()
                    .map(|&s| (s as f32 / u16::MAX as f32) * 2.0 - 1.0)
                    .collect();
                push_input(&converted, &buffer_clone)
            },
            err_fn,
            None,
        )?,
        _ => return Err(anyhow!("Unsupported input sample format")),
    };

    println!("Listening live... press Ctrl+C to stop.");
    stream.play()?;

    let samples_per_bit = (SAMPLE_RATE as u64 * BIT_MS / 1000) as usize;

    loop {
        std::thread::sleep(Duration::from_millis(200));

        let snapshot = {
            let buf = buffer.lock().map_err(|_| anyhow!("buffer poisoned"))?;
            if buf.len() < samples_per_bit * (PREAMBLE_BITS + 64) {
                continue;
            }
            buf.iter().copied().collect::<Vec<f32>>()
        };

        if let Some(message) = try_decode_live(&snapshot)? {
            println!(">>> {}", String::from_utf8_lossy(&message));

            let mut buf = buffer.lock().map_err(|_| anyhow!("buffer poisoned"))?;
            let drain = samples_per_bit * 200;
            for _ in 0..drain.min(buf.len()) {
                buf.pop_front();
            }
        }
    }
}

fn receive_once() -> Result<Vec<u8>> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .ok_or_else(|| anyhow!("No input device available"))?;

    let config_range = device.default_input_config()?;
    let sample_format = config_range.sample_format();
    let config: cpal::StreamConfig = config_range.into();

    let samples: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::new()));
    let samples_clone = Arc::clone(&samples);

    let err_fn = |err| eprintln!("input stream error: {err}");

    let stream = match sample_format {
        cpal::SampleFormat::F32 => device.build_input_stream(
            config,
            move |data: &[f32], _| {
                if let Ok(mut buf) = samples_clone.lock() {
                    buf.extend_from_slice(data);
                }
            },
            err_fn,
            None,
        )?,
        cpal::SampleFormat::I16 => device.build_input_stream(
            config,
            move |data: &[i16], _| {
                if let Ok(mut buf) = samples_clone.lock() {
                    buf.extend(data.iter().map(|&s| s as f32 / i16::MAX as f32));
                }
            },
            err_fn,
            None,
        )?,
        cpal::SampleFormat::U16 => device.build_input_stream(
            config,
            move |data: &[u16], _| {
                if let Ok(mut buf) = samples_clone.lock() {
                    buf.extend(
                        data.iter()
                            .map(|&s| (s as f32 / u16::MAX as f32) * 2.0 - 1.0),
                    );
                }
            },
            err_fn,
            None,
        )?,
        _ => return Err(anyhow!("Unsupported input sample format")),
    };

    println!("Listening... send a transmission now.");
    stream.play()?;
    std::thread::sleep(Duration::from_secs(15));

    let captured = samples
        .lock()
        .map_err(|_| anyhow!("capture buffer poisoned"))?
        .clone();

    try_decode_live(&captured)?.ok_or_else(|| anyhow!("No frame decoded"))
}

fn try_decode_live(samples: &[f32]) -> Result<Option<Vec<u8>>> {
    let samples_per_bit = (SAMPLE_RATE as u64 * BIT_MS / 1000) as usize;
    if samples.len() < samples_per_bit * (PREAMBLE_BITS + 16) {
        return Ok(None);
    }

    let mut best: Option<(usize, usize)> = None;

    for offset in 0..samples_per_bit.min(32) {
        let mut candidate_bits = Vec::new();
        let mut pos = offset;

        while pos + samples_per_bit <= samples.len() {
            let chunk = &samples[pos..pos + samples_per_bit];
            let mark = detect_tone(chunk, MARK_FREQ);
            let space = detect_tone(chunk, SPACE_FREQ);
            candidate_bits.push(mark > space);
            pos += samples_per_bit;
        }

        let score = preamble_score(&candidate_bits);
        if best.map_or(true, |(_, s)| score > s) {
            best = Some((offset, score));
        }
    }

    let (best_offset, best_score) = match best {
        Some(v) => v,
        None => return Ok(None),
    };

    if best_score < PREAMBLE_BITS / 2 {
        return Ok(None);
    }

    let mut bits = Vec::new();
    let mut pos = best_offset;
    while pos + samples_per_bit <= samples.len() {
        let chunk = &samples[pos..pos + samples_per_bit];
        let mark = detect_tone(chunk, MARK_FREQ);
        let space = detect_tone(chunk, SPACE_FREQ);
        bits.push(mark > space);
        pos += samples_per_bit;
    }

    let start = match find_sync_frame_start(&bits) {
        Some(s) => s,
        None => return Ok(None),
    };

    let payload_bits = &bits[start..];
    let bytes = bits_to_bytes(payload_bits);

    if bytes.len() < 3 {
        return Ok(None);
    }

    let len = u16::from_be_bytes([bytes[0], bytes[1]]) as usize;
    let encoded_len = len * REPETITIONS;

    if bytes.len() < 2 + encoded_len + 1 {
        return Ok(None);
    }

    let repeated_payload = &bytes[2..2 + encoded_len];
    let got_checksum = bytes[2 + encoded_len];

    let decoded = repetition_decode_bytes(repeated_payload);
    if decoded.len() != len {
        return Ok(None);
    }

    if checksum(&decoded) != got_checksum {
        return Ok(None);
    }

    Ok(Some(decoded))
}

fn find_sync_frame_start(bits: &[bool]) -> Option<usize> {
    let mut i = 0;
    while i + SYNC_WORD.len() <= bits.len() {
        if bits[i..i + SYNC_WORD.len()] == SYNC_WORD {
            return Some(i + SYNC_WORD.len());
        }
        i += 1;
    }
    None
}

fn push_input(data: &[f32], buffer: &Arc<Mutex<VecDeque<f32>>>) {
    if let Ok(mut buf) = buffer.lock() {
        for &s in data {
            if buf.len() > SAMPLE_RATE as usize * 30 {
                buf.pop_front();
            }
            buf.push_back(s);
        }
    }
}

/* ----------------------------- AUDIO I/O ----------------------------- */

fn play_samples(samples: &[f32]) -> Result<()> {
    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or_else(|| anyhow!("No output device available"))?;

    let config_range = device.default_output_config()?;
    let sample_format = config_range.sample_format();
    let config: cpal::StreamConfig = config_range.into();

    let audio = Arc::new(samples.to_vec());
    let idx = Arc::new(Mutex::new(0usize));
    let audio_clone = Arc::clone(&audio);
    let idx_clone = Arc::clone(&idx);
    let channels = config.channels as usize;

    let err_fn = |err| eprintln!("output stream error: {err}");

    let stream = match sample_format {
        cpal::SampleFormat::F32 => device.build_output_stream(
            config,
            move |out: &mut [f32], _| write_output_f32(out, channels, &audio_clone, &idx_clone),
            err_fn,
            None,
        )?,
        cpal::SampleFormat::I16 => device.build_output_stream(
            config,
            move |out: &mut [i16], _| write_output_i16(out, channels, &audio_clone, &idx_clone),
            err_fn,
            None,
        )?,
        cpal::SampleFormat::U16 => device.build_output_stream(
            config,
            move |out: &mut [u16], _| write_output_u16(out, channels, &audio_clone, &idx_clone),
            err_fn,
            None,
        )?,
        _ => return Err(anyhow!("Unsupported output sample format")),
    };

    stream.play()?;

    let duration_secs = samples.len() as f32 / SAMPLE_RATE as f32;
    std::thread::sleep(Duration::from_secs_f32(duration_secs + 1.0));

    Ok(())
}

fn write_output_f32(
    out: &mut [f32],
    channels: usize,
    audio: &Arc<Vec<f32>>,
    idx: &Arc<Mutex<usize>>,
) {
    let mut pos = idx.lock().unwrap_or_else(|e| e.into_inner());
    for frame in out.chunks_mut(channels) {
        let sample = audio.get(*pos).copied().unwrap_or(0.0);
        *pos += 1;
        for ch in frame {
            *ch = sample;
        }
    }
}

fn write_output_i16(
    out: &mut [i16],
    channels: usize,
    audio: &Arc<Vec<f32>>,
    idx: &Arc<Mutex<usize>>,
) {
    let mut pos = idx.lock().unwrap_or_else(|e| e.into_inner());
    for frame in out.chunks_mut(channels) {
        let sample = audio.get(*pos).copied().unwrap_or(0.0);
        *pos += 1;
        let v = (sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        for ch in frame {
            *ch = v;
        }
    }
}

fn write_output_u16(
    out: &mut [u16],
    channels: usize,
    audio: &Arc<Vec<f32>>,
    idx: &Arc<Mutex<usize>>,
) {
    let mut pos = idx.lock().unwrap_or_else(|e| e.into_inner());
    for frame in out.chunks_mut(channels) {
        let sample = audio.get(*pos).copied().unwrap_or(0.0);
        *pos += 1;
        let v = (((sample.clamp(-1.0, 1.0) + 1.0) * 0.5) * u16::MAX as f32) as u16;
        for ch in frame {
            *ch = v;
        }
    }
}

/* ----------------------------- FSK ----------------------------- */

fn bits_to_samples(bits: &[bool]) -> Vec<f32> {
    let samples_per_bit = (SAMPLE_RATE as u64 * BIT_MS / 1000) as usize;
    let mut out = Vec::with_capacity(bits.len() * samples_per_bit);

    for &bit in bits {
        let freq = if bit { MARK_FREQ } else { SPACE_FREQ };
        for n in 0..samples_per_bit {
            let t = n as f32 / SAMPLE_RATE as f32;
            out.push((2.0 * PI * freq * t).sin() * 0.25);
        }
    }

    out
}

fn detect_tone(samples: &[f32], freq: f32) -> f32 {
    let mut re = 0.0;
    let mut im = 0.0;

    for (i, &s) in samples.iter().enumerate() {
        let theta = 2.0 * PI * freq * i as f32 / SAMPLE_RATE as f32;
        re += s * theta.cos();
        im -= s * theta.sin();
    }

    (re * re + im * im).sqrt() / samples.len().max(1) as f32
}

fn preamble_score(bits: &[bool]) -> usize {
    if bits.len() < PREAMBLE_BITS {
        return 0;
    }
    let mut best = 0;
    for i in 0..=bits.len() - PREAMBLE_BITS {
        let score = (0..PREAMBLE_BITS)
            .filter(|&j| bits[i + j] == (j % 2 == 0))
            .count();
        best = best.max(score);
    }
    best
}

fn bits_to_bytes(bits: &[bool]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for chunk in bits.chunks(8) {
        if chunk.len() < 8 {
            break;
        }
        let mut byte = 0u8;
        for &bit in chunk {
            byte = (byte << 1) | u8::from(bit);
        }
        bytes.push(byte);
    }
    bytes
}

/* ----------------------------- Repetition coding ----------------------------- */

fn repetition_encode_bytes(data: &[u8]) -> Vec<u8> {
    let mut bits = Vec::new();
    for &byte in data {
        for i in (0..8).rev() {
            let bit = ((byte >> i) & 1) == 1;
            for _ in 0..REPETITIONS {
                bits.push(bit);
            }
        }
    }
    bits_to_bytes(&bits)
}

fn repetition_decode_bytes(encoded: &[u8]) -> Vec<u8> {
    let mut bits = Vec::new();
    for &byte in encoded {
        for i in (0..8).rev() {
            bits.push(((byte >> i) & 1) == 1);
        }
    }

    let mut decoded_bits = Vec::new();
    for chunk in bits.chunks(REPETITIONS) {
        if chunk.len() < REPETITIONS {
            break;
        }
        let ones = chunk.iter().filter(|&&b| b).count();
        decoded_bits.push(ones * 2 >= REPETITIONS);
    }

    let mut out = Vec::new();
    for chunk in decoded_bits.chunks(8) {
        if chunk.len() < 8 {
            break;
        }
        let mut byte = 0u8;
        for &bit in chunk {
            byte = (byte << 1) | u8::from(bit);
        }
        out.push(byte);
    }

    out
}

/* ----------------------------- Utils ----------------------------- */

fn checksum(data: &[u8]) -> u8 {
    data.iter().fold(0u8, |acc, &b| acc.wrapping_add(b))
}
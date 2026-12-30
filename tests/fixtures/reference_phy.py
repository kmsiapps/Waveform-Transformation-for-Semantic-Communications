"""Frozen reference functions. Tests supply their original numerical constants."""

def interleave(symbols, sequence, decode=False):
    if not decode:
        return symbols[sequence]
    undo = np.zeros_like(sequence)
    undo[sequence] = np.arange(sequence.size)
    return symbols[undo]


def interleave_payload_region(symbols, sequence, decode=False):
    n_seq = int(sequence.size)
    if symbols.size < n_seq:
        raise ValueError("payload shorter than interleaver")
    head = interleave(symbols[:n_seq], sequence, decode=decode)
    if symbols.size == n_seq:
        return head.astype(np.complex64)
    return np.concatenate([head, symbols[n_seq:]], axis=0).astype(np.complex64)


def apply_sorted_q(symbols, q_sequence, latent_side, latent_channels, decode=False):
    if q_sequence is None:
        raise ValueError("q_sequence is unavailable")
    expected_symbols = int(latent_side) * int(latent_side) * int(latent_channels)
    n_symbols = int(symbols.size)
    if n_symbols < expected_symbols:
        raise ValueError(f"Q op expects at least {expected_symbols} symbols, got {n_symbols}")
    head = symbols[:expected_symbols]
    tail = symbols[expected_symbols:]
    grid = head.reshape(int(latent_side), int(latent_side), int(latent_channels))
    realimag = np.concatenate([grid.real, grid.imag], axis=-1).reshape(-1)
    q_sequence = np.asarray(q_sequence, dtype=np.int32)
    if realimag.size != q_sequence.size:
        raise ValueError(f"Q sequence length mismatch: {q_sequence.size} vs {realimag.size}")
    if decode:
        undo = np.zeros_like(q_sequence)
        undo[q_sequence] = np.arange(q_sequence.size)
        realimag = realimag[undo]
    else:
        realimag = realimag[q_sequence]
    realimag = realimag.reshape(int(latent_side), int(latent_side), 2 * int(latent_channels))
    out = realimag[..., : int(latent_channels)] + 1j * realimag[..., int(latent_channels) :]
    out = out.reshape(-1).astype(np.complex64)
    if tail.size == 0:
        return out
    return np.concatenate([out, tail.astype(np.complex64)], axis=0)


def nearest_divisor_le_sqrt(n):
    s = int(np.sqrt(n))
    for d in range(s, 0, -1):
        if n % d == 0:
            return d
    return 1


def dd_to_tf(x_dd):
    return np.fft.fft(np.fft.ifft(x_dd, axis=1, norm="ortho"), axis=2, norm="ortho")


def tf_to_dd(y_tf):
    return np.fft.ifft(np.fft.fft(y_tf, axis=1, norm="ortho"), axis=2, norm="ortho")


def dither_seed(cfg, base_seed):
    seed = int(base_seed) & 0xFFFFFFFF
    seed ^= (int(cfg["encoding_snr"]) & 0xFF) << 1
    seed ^= (int(cfg["pilot_power"]) & 0xFF) << 9
    seed ^= MOD_MAP.get(cfg["baseband_mod"], 7) << 16
    for ch in str(cfg["op_order"]):
        seed = ((seed * 1315423911) ^ ord(ch)) & 0xFFFFFFFF
    return seed


def dither_apply(x, seed, inverse=False):
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=x.size).astype(np.float32)
    if inverse:
        theta = -theta
    return (x.reshape(-1) * np.exp(1j * theta)).astype(np.complex64).reshape(x.shape)


def reshape_for_u(iq_flat, use_square_grid, sqr_len=None):
    if use_square_grid:
        sqr_len = nearest_divisor_le_sqrt(iq_flat.size) if sqr_len is None else int(sqr_len)
        return iq_flat.reshape(1, -1, sqr_len), sqr_len
    return iq_flat.reshape(1, -1, N_SC), None


def apply_u(iq_flat, cfg, inverse=False, sqr_len=None):
    x_3d, sqr_len = reshape_for_u(iq_flat, cfg["use_square_grid"], sqr_len=sqr_len)
    if cfg["baseband_mod"] == "SFFT":
        out = tf_to_dd(x_3d) if inverse else dd_to_tf(x_3d)
    elif cfg["baseband_mod"] == "DFT_S_OFDM":
        out = np.fft.ifft(x_3d, axis=-1, norm="ortho") if inverse else np.fft.fft(x_3d, axis=-1, norm="ortho")
    else:
        out = x_3d
    return out.reshape(-1).astype(np.complex64), sqr_len


def apply_op_sequence(iq_flat, cfg, interleaving_sequence, q_sequence, base_seed, inverse=False, sqr_len=None):
    order = str(cfg["op_order"]).upper()
    seq = list(order if inverse else order[::-1])
    out = iq_flat.astype(np.complex64)
    for op in seq:
        if op == "D":
            out = dither_apply(out, dither_seed(cfg, base_seed), inverse=inverse)
        elif op == "P":
            out = interleave_payload_region(out, interleaving_sequence, decode=inverse)
        elif op == "Q":
            out = apply_sorted_q(
                out,
                q_sequence["perm"],
                latent_side=q_sequence["latent_side"],
                latent_channels=q_sequence["latent_channels"],
                decode=inverse,
            )
        elif op == "U":
            out, sqr_len = apply_u(out, cfg, inverse=inverse, sqr_len=sqr_len)
        else:
            raise ValueError(f"unsupported op {op}")
    return out.astype(np.complex64), sqr_len


def get_zc_sequence(n, q=25):
    m = np.arange(n)
    seq = -np.pi * q * m * (m + 1) / n
    return (np.cos(seq) + 1j * np.sin(seq)).astype(np.complex64)


def sss_sequence(n, q):
    rng = np.random.default_rng(q)
    return (2 * rng.integers(0, 2, size=n) - 1 + 0.0j).astype(np.complex64)


def build_resource_map_template(n_ports):
    resource = np.zeros((n_ports, NUM_SUBFRAME_PER_FRAME, NUM_SLOT_PER_SUBFRAME, NUM_SYMBOLS_PER_SLOT, N_SC), dtype=np.complex64)
    data_mask = np.ones_like(resource, dtype=bool)
    resource[:, 0, 0, :, :] = 0
    resource[:, -1, -1, :, :] = 0
    data_mask[:, 0, 0, :, :] = False
    data_mask[:, -1, -1, :, :] = False

    pss = np.zeros(N_SC, dtype=np.complex64)
    pss_start = N_SC - 63 - ((N_SC - 63) // 2)
    pss[pss_start:pss_start + 62] = get_zc_sequence(62, 25) * np.sqrt(PSS_POWER_MULTIPLIER)
    sss0 = np.zeros(N_SC, dtype=np.complex64)
    sss1 = np.zeros(N_SC, dtype=np.complex64)
    sss0[pss_start:pss_start + 62] = sss_sequence(62, 0)
    sss1[pss_start:pss_start + 62] = sss_sequence(62, 1)
    for sfn in [0, 5]:
        resource[:, sfn, 0, 6, :] = pss
        data_mask[:, sfn, 0, 6, :] = False
    resource[:, 0, 0, 5, :] = sss0
    resource[:, 5, 0, 5, :] = sss1
    data_mask[:, 0, 0, 5, :] = False
    data_mask[:, 5, 0, 5, :] = False

    dmrs_symbol_idx = 0
    dmrs_base = get_zc_sequence(N_SC // n_ports, 1) * np.sqrt(DMRS_POWER_MULTIPLIER)
    for ant in range(n_ports):
        resource[ant, :, :, dmrs_symbol_idx, :] = 0
        data_mask[ant, :, :, dmrs_symbol_idx, :] = False
        resource[ant, :, :, dmrs_symbol_idx, ant::n_ports] = dmrs_base.reshape(1, 1, -1)
    return resource, data_mask, dmrs_base.astype(np.complex64), dmrs_symbol_idx


def payload_positions(data_mask):
    positions = []
    for sf in range(data_mask.shape[1]):
        for slot in range(data_mask.shape[2]):
            for sym in range(data_mask.shape[3]):
                for sc in range(data_mask.shape[-1]):
                    for ant in range(data_mask.shape[0]):
                        if data_mask[ant, sf, slot, sym, sc]:
                            positions.append((ant, sf, slot, sym, sc))
    return positions


def insert_payload(resource_map, positions, payload):
    if len(payload) > len(positions):
        raise ValueError("payload exceeds frame capacity")
    out = resource_map.copy()
    for idx, value in zip(positions[:len(payload)], payload):
        out[idx] = value
    return out


def extract_payload(resource_maps_eq, positions, payload_len):
    out = np.empty(payload_len, dtype=np.complex64)
    for i, idx in enumerate(positions[:payload_len]):
        out[i] = resource_maps_eq[idx]
    return out


def ofdm_modulate(resource_map, pilot_power):
    fft_symbols = np.zeros((resource_map.shape[0], NUM_SUBFRAME_PER_FRAME, NUM_SLOT_PER_SUBFRAME, NUM_SYMBOLS_PER_SLOT, FFT_SIZE), dtype=np.complex64)
    half = N_SC // 2
    fft_symbols[..., 1:half + 1] = resource_map[..., half:]
    fft_symbols[..., -half:] = resource_map[..., :half]
    td = np.fft.ifft(fft_symbols, axis=-1, norm="ortho").astype(np.complex64)
    cp0 = np.concatenate([td[..., 0:1, -FIRST_CP_LEN:], td[..., 0:1, :]], axis=-1)
    cpn = np.concatenate([td[..., 1:, -NORMAL_CP_LEN:], td[..., 1:, :]], axis=-1)
    tdcp = np.concatenate(
        [
            cp0.reshape(resource_map.shape[0], NUM_SUBFRAME_PER_FRAME, NUM_SLOT_PER_SUBFRAME, -1),
            cpn.reshape(resource_map.shape[0], NUM_SUBFRAME_PER_FRAME, NUM_SLOT_PER_SUBFRAME, -1),
        ],
        axis=-1,
    )
    tdcp *= np.sqrt(POWER) / POWER_NORMS[pilot_power]
    return tdcp.reshape(resource_map.shape[0], -1).astype(np.complex64)


def ofdm_demodulate(frame_rcv):
    x = frame_rcv.reshape(frame_rcv.shape[0], NUM_SUBFRAME_PER_FRAME * NUM_SLOT_PER_SUBFRAME, -1)
    x = x[..., FIRST_CP_LEN - NORMAL_CP_LEN:]
    x = x.reshape(frame_rcv.shape[0], NUM_SUBFRAME_PER_FRAME * NUM_SLOT_PER_SUBFRAME * NUM_SYMBOLS_PER_SLOT, -1)
    x = x[..., NORMAL_CP_LEN:]
    x = np.fft.fft(x, axis=-1, norm="ortho").astype(np.complex64)
    x = x.reshape(frame_rcv.shape[0], NUM_SUBFRAME_PER_FRAME, NUM_SLOT_PER_SUBFRAME, NUM_SYMBOLS_PER_SLOT, FFT_SIZE)
    out = np.zeros((frame_rcv.shape[0], NUM_SUBFRAME_PER_FRAME, NUM_SLOT_PER_SUBFRAME, NUM_SYMBOLS_PER_SLOT, N_SC), dtype=np.complex64)
    half = N_SC // 2
    out[..., half:] = x[..., 1:half + 1]
    out[..., :half] = x[..., -half:]
    return out


def build_sync_reference(resource_map, pilot_power):
    fft_symbols = np.zeros((resource_map.shape[0], NUM_SUBFRAME_PER_FRAME, NUM_SLOT_PER_SUBFRAME, NUM_SYMBOLS_PER_SLOT, FFT_SIZE), dtype=np.complex64)
    half = N_SC // 2
    fft_symbols[..., 1:half + 1] = resource_map[..., half:]
    fft_symbols[..., -half:] = resource_map[..., :half]
    td = np.fft.ifft(fft_symbols, axis=-1, norm="ortho").astype(np.complex64)
    cp_other = np.concatenate([td[..., 1:, -NORMAL_CP_LEN:], td[..., 1:, :]], axis=-1)
    cp_other *= np.sqrt(POWER) / POWER_NORMS[pilot_power]
    return cp_other[0, 0, 0, 4:, :].reshape(-1).astype(np.complex64)


def estimate_channel(resource_maps_rcv, dmrs_base, dmrs_symbol_idx):
    h_est = np.zeros((NUM_SUBFRAME_PER_FRAME, NUM_SLOT_PER_SUBFRAME, N_SC, N_PORTS, N_PORTS), dtype=np.complex64)
    pilot_idx_by_tx = [np.arange(tx, N_SC, N_PORTS, dtype=np.int32) for tx in range(N_PORTS)]
    full_idx = np.arange(N_SC, dtype=np.float32)
    for rx in range(N_PORTS):
        for tx in range(N_PORTS):
            pilot_idx = pilot_idx_by_tx[tx]
            pilot_grid = resource_maps_rcv[rx, :, :, dmrs_symbol_idx, :]
            pilot_obs = pilot_grid[:, :, pilot_idx] / dmrs_base.reshape(1, 1, -1)
            for sf in range(NUM_SUBFRAME_PER_FRAME):
                for slot in range(NUM_SLOT_PER_SUBFRAME):
                    hp = pilot_obs[sf, slot]
                    h_real = np.interp(full_idx, pilot_idx.astype(np.float32), hp.real.astype(np.float32))
                    h_imag = np.interp(full_idx, pilot_idx.astype(np.float32), hp.imag.astype(np.float32))
                    h_est[sf, slot, :, rx, tx] = (h_real + 1j * h_imag).astype(np.complex64)
    if scipy is not None:
        h_real = scipy.ndimage.gaussian_filter1d(
            h_est.real,
            sigma=float(CHANNEL_EST_FREQ_SMOOTH_SIGMA),
            axis=2,
            mode="nearest",
        )
        h_imag = scipy.ndimage.gaussian_filter1d(
            h_est.imag,
            sigma=float(CHANNEL_EST_FREQ_SMOOTH_SIGMA),
            axis=2,
            mode="nearest",
        )
        h_real = scipy.ndimage.gaussian_filter1d(
            h_real,
            sigma=float(CHANNEL_EST_TIME_SMOOTH_SIGMA),
            axis=0,
            mode="nearest",
        )
        h_imag = scipy.ndimage.gaussian_filter1d(
            h_imag,
            sigma=float(CHANNEL_EST_TIME_SMOOTH_SIGMA),
            axis=0,
            mode="nearest",
        )
        h_real = scipy.ndimage.gaussian_filter1d(
            h_real,
            sigma=float(CHANNEL_EST_TIME_SMOOTH_SIGMA),
            axis=1,
            mode="nearest",
        )
        h_imag = scipy.ndimage.gaussian_filter1d(
            h_imag,
            sigma=float(CHANNEL_EST_TIME_SMOOTH_SIGMA),
            axis=1,
            mode="nearest",
        )
        h_est = (h_real + 1j * h_imag).astype(np.complex64)
    return h_est.astype(np.complex64)


def estimate_noise_variance(resource_maps_rcv, h_est, dmrs_base, dmrs_symbol_idx):
    dmrs_ref = dmrs_base.reshape(1, 1, -1).astype(np.complex64)
    sigma2_vals = []
    for tx in range(N_PORTS):
        pilot_idx = np.arange(tx, N_SC, N_PORTS, dtype=np.int32)
        h_tx = np.take(h_est[:, :, :, :, tx], pilot_idx, axis=2)
        x_ref = dmrs_ref
        pred = h_tx * x_ref[..., None]
        obs = np.transpose(np.take(resource_maps_rcv[:, :, :, dmrs_symbol_idx, :], pilot_idx, axis=-1), (1, 2, 3, 0))
        err = obs - pred
        sigma2_vals.append(np.mean(np.abs(err) ** 2))
    sigma2 = float(np.mean(sigma2_vals)) if sigma2_vals else float(MMSE_SIGMA2_FLOOR)
    return float(max(sigma2, float(MMSE_SIGMA2_FLOOR)))


def build_equalizer_matrices(h_est, sigma2=None, mode=None):
    eq_mode = str(EQUALIZER_MODE if mode is None else mode).upper()
    g_eq = np.zeros_like(h_est, dtype=np.complex64)
    eye = np.eye(N_PORTS, dtype=np.complex64)
    lam = np.complex64(float(max(float(MMSE_SIGMA2_FLOOR), 0.0 if sigma2 is None else sigma2)))
    for sf in range(NUM_SUBFRAME_PER_FRAME):
        for slot in range(NUM_SLOT_PER_SUBFRAME):
            for sc in range(N_SC):
                h = h_est[sf, slot, sc]
                if eq_mode == "ZF":
                    g_eq[sf, slot, sc] = np.linalg.pinv(h).astype(np.complex64)
                else:
                    hh = np.conj(h.T) @ h
                    g_eq[sf, slot, sc] = np.linalg.solve(hh + lam * eye, np.conj(h.T)).astype(np.complex64)
    return g_eq


def apply_equalizer_matrices(resource_maps_rcv, g_eq):
    out = np.zeros((N_PORTS, NUM_SUBFRAME_PER_FRAME, NUM_SLOT_PER_SUBFRAME, NUM_SYMBOLS_PER_SLOT, N_SC), dtype=np.complex64)
    for sf in range(NUM_SUBFRAME_PER_FRAME):
        for slot in range(NUM_SLOT_PER_SUBFRAME):
            for sc in range(N_SC):
                w = g_eq[sf, slot, sc]
                y = resource_maps_rcv[:, sf, slot, :, sc]
                out[:, sf, slot, :, sc] = (w @ y).astype(np.complex64)
    return out

-- LiveClip-VN online streaming pipeline schema (PostgreSQL 16)
-- Reference: stream/ke_hoach_khung_v2.md (Section 7)

CREATE TABLE IF NOT EXISTS sessions (
    stream_id       TEXT PRIMARY KEY,
    shop            TEXT NOT NULL DEFAULT '',
    channel         TEXT NOT NULL DEFAULT '',
    source          TEXT NOT NULL DEFAULT 'replay',
    speed           DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ended_at        TIMESTAMPTZ,
    status          TEXT NOT NULL DEFAULT 'running',
    clock_offset_s  DOUBLE PRECISION,
    features        JSONB  -- 2/1: optional steps chosen when the room was opened (stream/features.py); NULL = docker/.env
);

CREATE TABLE IF NOT EXISTS sentences (
    stream_id       TEXT NOT NULL,
    utt_id          TEXT NOT NULL,
    "start"         DOUBLE PRECISION NOT NULL,
    "end"           DOUBLE PRECISION NOT NULL,
    text            TEXT NOT NULL DEFAULT '',
    asr             TEXT NOT NULL DEFAULT 'phowhisper',
    probs           DOUBLE PRECISION[3],
    phase           TEXT,
    phase_final     TEXT,
    probs_final     DOUBLE PRECISION[3],
    product         TEXT,
    lag_s           DOUBLE PRECISION,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (stream_id, utt_id)
);
CREATE INDEX IF NOT EXISTS idx_sentences_stream_start ON sentences (stream_id, "start");

CREATE TABLE IF NOT EXISTS products (
    stream_id       TEXT NOT NULL,
    product         TEXT NOT NULL,
    version         INTEGER NOT NULL DEFAULT 1,
    name            TEXT NOT NULL DEFAULT '',
    segments        JSONB NOT NULL DEFAULT '[]'::jsonb,
    status          TEXT NOT NULL DEFAULT 'open',
    opened_t        DOUBLE PRECISION,
    closed_t        DOUBLE PRECISION,
    viewers_avg     DOUBLE PRECISION,
    viewers_pct     DOUBLE PRECISION,
    detected_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (stream_id, product, version)
);
CREATE INDEX IF NOT EXISTS idx_products_stream_status ON products (stream_id, status);

CREATE TABLE IF NOT EXISTS cards (
    stream_id       TEXT NOT NULL,
    product         TEXT NOT NULL,
    version         INTEGER NOT NULL DEFAULT 1,
    name            TEXT NOT NULL DEFAULT '',
    brand           TEXT NOT NULL DEFAULT '',
    category        TEXT NOT NULL DEFAULT '',
    sale_price      BIGINT,
    list_price      BIGINT,
    claims          JSONB NOT NULL DEFAULT '[]'::jsonb,
    claim_sources   JSONB NOT NULL DEFAULT '[]'::jsonb,  -- 2/12: llm/claim_source.py, one {claim, ok, t, text} per claim
    price_hint      TEXT NOT NULL DEFAULT '',
    price_time      TEXT NOT NULL DEFAULT '',
    sale_quote      TEXT NOT NULL DEFAULT '',            -- 8/12: card v7, host sentence the price was taken from
    sale_quote_ok   BOOLEAN,                             -- 8/12: quote found in host words (NULL = nothing to check)
    sale_quote_t    DOUBLE PRECISION,                    -- 8/12: second of the matched host sentence
    prices          JSONB NOT NULL DEFAULT '[]'::jsonb,  -- 8/12: card v7, every price the host said {gia, loai, cau}
    items           JSONB NOT NULL DEFAULT '[]'::jsonb,  -- 18/12: llm/khai_mon.py (LIVECLIP_ITEMIZE=1), items sold in
                                                         -- the segment {ten, loai, ban, utt_id, t, trich, trich_ok}
    catalog         JSONB NOT NULL DEFAULT '{}'::jsonb,  -- 26/12: llm/danh_muc.py (LIVECLIP_CATALOG=1), the shop product the
                                                         -- card was matched to {title, name, host_name, reason, product_id,
                                                         -- price, list_price}, or {host_name, suggest}; pinned = on screen then
    model           TEXT NOT NULL DEFAULT '',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (stream_id, product, version)
);

-- 2/1: the name the shop chose on the page for a product (stream/common.py CARD_NAME)
CREATE TABLE IF NOT EXISTS name_choices (
    stream_id       TEXT NOT NULL,
    product         TEXT NOT NULL,
    choice          TEXT NOT NULL DEFAULT '',            -- 'pick' (name = a product of the list), 'host', '' = undone
    name            TEXT NOT NULL DEFAULT '',
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (stream_id, product)
);

-- 26/12: product list of a TikTok channel, kept between live sessions (stream/shop_catalog.py)
CREATE TABLE IF NOT EXISTS shop_products (
    channel         TEXT NOT NULL,
    product_id      TEXT NOT NULL,
    title           TEXT NOT NULL,
    brand           TEXT NOT NULL DEFAULT '',
    price           BIGINT,                              -- price on the shop page when fetched, not the live price
    list_price      BIGINT,                              -- price before discount on the shop page
    url             TEXT NOT NULL DEFAULT '',
    source          TEXT NOT NULL DEFAULT '',
    active          BOOLEAN NOT NULL DEFAULT TRUE,       -- FALSE when a later full load no longer has the product
    fetched_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (channel, product_id)
);

CREATE TABLE IF NOT EXISTS clips (
    stream_id       TEXT NOT NULL,
    clip_id         TEXT NOT NULL,
    version         INTEGER NOT NULL DEFAULT 1,
    product         TEXT NOT NULL,
    "start"         DOUBLE PRECISION NOT NULL,
    "end"           DOUBLE PRECISION NOT NULL,
    seg_no          INTEGER NOT NULL DEFAULT 1,
    rank            INTEGER NOT NULL DEFAULT 1,
    status          TEXT NOT NULL DEFAULT 'khong',
    intro           TEXT NOT NULL DEFAULT '',
    deal            TEXT NOT NULL DEFAULT '',
    scores          JSONB NOT NULL DEFAULT '{}'::jsonb,
    why             TEXT NOT NULL DEFAULT '',
    flags           TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    lufs_before     DOUBLE PRECISION,
    lufs_after      DOUBLE PRECISION,
    file            TEXT NOT NULL DEFAULT '',
    export_error    TEXT NOT NULL DEFAULT '',
    shop_choice     TEXT NOT NULL DEFAULT '',
    viewers_avg     DOUBLE PRECISION,
    viewers_pct     DOUBLE PRECISION,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    exported_at     TIMESTAMPTZ,
    PRIMARY KEY (stream_id, clip_id, version)
);
CREATE INDEX IF NOT EXISTS idx_clips_stream_prod ON clips (stream_id, product, version);

CREATE TABLE IF NOT EXISTS room_stats (
    stream_id       TEXT NOT NULL,
    window_start    DOUBLE PRECISION NOT NULL,
    window_len      INTEGER NOT NULL,
    comments        INTEGER NOT NULL DEFAULT 0,
    commenters      INTEGER NOT NULL DEFAULT 0,
    viewers_avg     DOUBLE PRECISION,
    viewers_max     INTEGER,
    likes           INTEGER NOT NULL DEFAULT 0,
    gifts           INTEGER NOT NULL DEFAULT 0,
    share_ban       DOUBLE PRECISION,
    share_gia_chot  DOUBLE PRECISION,
    share_khac      DOUBLE PRECISION,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (stream_id, window_start, window_len)
);

CREATE TABLE IF NOT EXISTS llm_calls (
    id              BIGSERIAL PRIMARY KEY,
    stream_id       TEXT NOT NULL DEFAULT '',
    job             TEXT NOT NULL,
    provider        TEXT NOT NULL,
    model           TEXT NOT NULL,
    tokens_in       INTEGER NOT NULL DEFAULT 0,
    tokens_out      INTEGER NOT NULL DEFAULT 0,
    cost_usd        DOUBLE PRECISION,
    seconds         DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    error           TEXT,
    at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_llm_calls_stream_job ON llm_calls (stream_id, job);

CREATE TABLE IF NOT EXISTS model_registry (
    name            TEXT NOT NULL,
    version         TEXT NOT NULL,
    kind            TEXT NOT NULL,
    path            TEXT NOT NULL DEFAULT '',
    params          JSONB NOT NULL DEFAULT '{}'::jsonb,
    metrics         JSONB NOT NULL DEFAULT '{}'::jsonb,
    active          BOOLEAN NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (name, version)
);

-- Raw auxiliary events stored for J3 (LightGBM comments/pins + viewer percentiles)
CREATE TABLE IF NOT EXISTS raw_events (
    stream_id       TEXT NOT NULL,
    kind            TEXT NOT NULL,
    seq             BIGINT NOT NULL,
    t               DOUBLE PRECISION NOT NULL,
    payload         JSONB NOT NULL,
    PRIMARY KEY (stream_id, kind, seq)
);
CREATE INDEX IF NOT EXISTS idx_raw_events_stream_kind_t ON raw_events (stream_id, kind, t);

-- Default active model registry entries (match 27/11 offline baseline)
INSERT INTO model_registry (name, version, kind, path, params, metrics, active)
VALUES
    ('phase_g3', 'phobert_g3x5@20261125_0105', 'phobert', 'data/phase_runs/20261125_0105/runs',
     '{"groups":"3","prev":2,"next":2,"cmt":0,"folds":5}'::jsonb,
     '{"test_macro_f1":0.787}'::jsonb, TRUE),
    ('stack_g3', 'stackF50@20261125_0105', 'lightgbm', 'model/stack_g3.json',
     '{"set":"F","rounds":50}'::jsonb,
     '{"test_macro_f1":0.815}'::jsonb, TRUE),
    ('segment', 'seg_v2c_c300_split240', 'prompt', 'llm/segment.py',
     '{"provider":"kaggle","model":"google/gemini-3-flash-preview","method":"v2c","chunk_seconds":300,"split_seconds":240,"temperature":0.0,"min_run":30.0}'::jsonb,
     '{"test_f1_15s":0.73,"test_f1_30s":0.84,"matched":"66/71"}'::jsonb, TRUE),
    ('card', 'card_v7', 'prompt', 'llm/card.py',
     '{"provider":"kaggle","model":"google/gemini-3-flash-preview","prompt":"v7","max_tokens":32768}'::jsonb,
     '{"test_sale_price":"14/18","test_invented_price":"3/53"}'::jsonb, TRUE),
    ('clip_judge', 'clip_j2_minimal', 'prompt', 'highlight/cham_clip.py',
     '{"provider":"kaggle","model":"google/gemini-3-flash-preview","prompt":"clip_j2","thinking":"minimal"}'::jsonb,
     '{"test_clips_per_product":3.7,"test_hit_gold_pct":94.0}'::jsonb, TRUE),
    ('itemize', 'khai_v6_minimal', 'prompt', 'llm/khai_mon.py',
     '{"provider":"kaggle","model":"google/gemini-3-flash-preview","prompt":"khai_v6","thinking":"minimal","with_prev":true,"max_tokens":8192}'::jsonb,
     '{"dev_merged_named":"12/19","test_merged_named":"4/5","test_items_per_product":2.33,"test_extra_items_pct":7}'::jsonb, TRUE)
ON CONFLICT (name, version) DO NOTHING;

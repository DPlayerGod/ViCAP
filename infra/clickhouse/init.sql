-- Bảng phục vụ dashboard (Superset) và web app (FastAPI). Nạp từ Iceberg (src/vicap/pipelines/load_clickhouse.py).
-- Chạy một lần khi volume ClickHouse còn trống (docker-entrypoint-initdb.d); volume đã có dữ liệu thì
-- `make clickhouse-schema` (mọi lệnh đều IF NOT EXISTS, chạy lại an toàn).
-- ReplacingMergeTree: nạp lại cùng khoá thì giữ bản có cột version lớn nhất; truy vấn dùng FINAL.

CREATE DATABASE IF NOT EXISTS vicap;

CREATE TABLE IF NOT EXISTS vicap.video_predictions
(
    video_id      String,
    username      String,
    probs         Array(Float32),   -- 20 xác suất, thứ tự nhãn như mô hình
    labels        Array(String),    -- decide(P, 0.75, at_least_one=True)
    threshold     Float32,
    model_name    String,
    model_version String,
    model_run_id  String,
    batch_id      String,
    predicted_at  DateTime64(6, 'UTC')
)
ENGINE = ReplacingMergeTree(predicted_at)
ORDER BY video_id;

CREATE TABLE IF NOT EXISTS vicap.creator_profiles
(
    username     String,
    n_videos     Int32,
    label_ratios Array(Float32),       -- 19 nhãn, bỏ Others
    main_label   Nullable(String),
    confidence   LowCardinality(String), -- low / medium / high
    model_run_id String,
    batch_id     String,
    updated_at   DateTime64(6, 'UTC')
)
ENGINE = ReplacingMergeTree(updated_at)
ORDER BY username;

CREATE TABLE IF NOT EXISTS vicap.creator_profile_history
(
    snapshot_date Date,
    username      String,
    n_videos      Int32,
    label_ratios  Array(Float32),
    main_label    Nullable(String),
    confidence    LowCardinality(String),
    model_run_id  String,
    batch_id      String,
    updated_at    DateTime64(6, 'UTC')
)
ENGINE = ReplacingMergeTree(updated_at)
PARTITION BY toYYYYMM(snapshot_date)
ORDER BY (snapshot_date, username);

-- Metadata video cho web app, lấy vài cột của silver.videos
CREATE TABLE IF NOT EXISTS vicap.video_meta
(
    video_id      String,
    username      String,
    caption       Nullable(String),
    posted_at     Nullable(DateTime64(6, 'UTC')),
    play_count    Nullable(Int64),
    like_count    Nullable(Int64),
    comment_count Nullable(Int64),
    share_count   Nullable(Int64),
    save_count    Nullable(Int64),
    thumbnail_key Nullable(String),  -- key trong bucket raw: videos/{video_id}/cover.{jpg|png}
    updated_at    DateTime64(6, 'UTC')
)
ENGINE = ReplacingMergeTree(updated_at)
ORDER BY video_id;

-- bảng tạo trước khi có 2 cột này
ALTER TABLE vicap.video_meta ADD COLUMN IF NOT EXISTS share_count Nullable(Int64) AFTER comment_count;
ALTER TABLE vicap.video_meta ADD COLUMN IF NOT EXISTS save_count Nullable(Int64) AFTER share_count;

-- Hồ sơ TikTok của creator (silver.creators): bio, follower, tổng tim, tổng video
CREATE TABLE IF NOT EXISTS vicap.creator_meta
(
    username        String,           -- viết thường
    unique_id       String,
    nickname        Nullable(String),
    bio             Nullable(String),
    verified        Nullable(Bool),
    private_account Nullable(Bool),
    follower_count  Nullable(Int64),
    following_count Nullable(Int64),
    heart_count     Nullable(Int64),
    video_count     Nullable(Int64),
    crawl_ts        DateTime64(6, 'UTC'),
    batch_id        String,
    updated_at      DateTime64(6, 'UTC')
)
ENGINE = ReplacingMergeTree(updated_at)
ORDER BY username;

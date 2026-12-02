// 10-root-data.js — 맨 위 개념, 데이터와 실행 규모

c('mini-gpt', 'mini GPT LLM 과제', 'gpt-lab-v2 · next-token LM · sentiment', {
  s: 'NSMC 영화 리뷰로 작은 GPT를 직접 만들어, 글자가 token → attention → 다음 token 예측 → 문장 분류로 이어지는 흐름을 손으로 확인하는 과제.',
  d: `목표는 좋은 문장이나 높은 정확도가 아니라 **각 부품이 왜 필요한지 설명할 수 있는 것**이다. 생성 문장이 어색하고 분류 정확도가 낮아도 실패가 아니다.

- 데이터: [[nsmc-data]] 리뷰 텍스트로 사전 학습하고, 같은 리뷰의 긍정·부정 라벨로 분류를 학습한다.
- 순서: [[bpe]] → [[dataset]] → [[embedding]] → [[attention]] → [[mha]] → [[block]] → [[gpt-model]] → [[training]] · [[generation]] → [[finetune]].
- 규모: 계산 하나(Unit)에서 전체 pipeline(Smoke) → Light → Basic 으로 넓힌다 — [[run-scales]].

직접 구현하는 것은 신경망 계산의 핵심 TODO뿐이고, 학습 루프 · checkpoint · sampling 같은 보조 코드는 제공된다. 진행 규칙은 [[workflow]], 출발점이 되는 개념은 [[day1-llm]].`,
});

// ── 데이터 ──
c('nsmc-data', 'NSMC 데이터', 'NAVER Sentiment Movie Corpus', {
  s: '사전 학습용 리뷰 텍스트와 감성 분류용 라벨 데이터를 한 원본에서 만든다.',
  d: `원본은 [[nsmc-source]]이고, [[download-data]]가 이를 두 갈래로 나눈다.

- 라벨을 버린 리뷰 텍스트 → [[lm-text]] (다음 token 예측용, 라벨이 필요 없다)
- 리뷰 + 0/1 라벨 → [[sentiment-jsonl]] (감성 분류용)

처음부터 전체를 쓰지 않고 [[run-scales|실행 규모]]에 따라 앞쪽 일부만 잘라 쓴다.`,
});
c('nsmc-source', 'NSMC 원본', 'e9t/nsmc · ratings_train/test.txt', {
  s: '네이버 영화 리뷰 원문과 감성 라벨(부정 0, 긍정 1)이 탭으로 구분된 공개 말뭉치.',
  d: `컬럼은 «id», «document», «label» 셋이다. 라이선스는 CC0 1.0이라 자유롭게 쓸 수 있다.

리뷰가 짧고 구어체(«ㅋㅋ», 맞춤법 파괴, 이모티콘)가 많아서 [[utf8-bytes|byte-level]] 토크나이저가 처음 보는 표기도 <unk> 없이 처리한다는 장점이 잘 드러난다.`,
});
c('download-data', 'download_data.py', 'prepare_data · _write_lm_files', {
  s: 'NSMC를 내려받아 사전 학습 텍스트와 감성 분류 JSONL 다섯 파일을 만든다.',
  f: 'download_data.py:96',
  d: `train TSV를 seed 42로 섞은 뒤 8%를 분류 val로 떼고, 나머지에서 사전 학습 텍스트(최대 150만 자)를 만든다.

**분류 val/test 리뷰가 사전 학습 텍스트에 섞이지 않게** 분류 train 부분만 [[lm-text]]로 쓴다는 점이 중요하다. 섞이면 backbone이 평가용 문장을 미리 본 셈이 되어 [[accuracy]]가 부풀려진다.

데이터 파일은 commit하지 않는다. Colab 런타임이 끊기면 다시 실행해 만든다.`,
  code: String.raw`    rng = random.Random(seed)
    rng.shuffle(train_rows)

    val_size = max(1, int(len(train_rows) * val_ratio))
    val_rows = train_rows[:val_size]
    train_rows_for_cls = train_rows[val_size:]

    # 감성 분류 val/test 리뷰가 사전 학습 텍스트에 섞이지 않도록 분류 train 부분만 사용합니다.
    _write_lm_files(train_rows_for_cls, lm_char_limit=lm_char_limit, val_ratio=val_ratio)
    _write_jsonl(SENTIMENT_TRAIN_PATH, train_rows_for_cls)
    _write_jsonl(SENTIMENT_VAL_PATH, val_rows)
    _write_jsonl(SENTIMENT_TEST_PATH, test_rows)`,
});
c('lm-text', '사전 학습 텍스트', 'nsmc_lm_train.txt · nsmc_lm_val.txt', {
  s: '리뷰를 줄바꿈으로 이어 붙인 긴 텍스트 — 라벨 없이 다음 token 예측만 배운다.',
  d: `리뷰 하나가 한 줄이다. 92%는 train, 8%는 val로 나뉜다(전체 약 140만 자).

라벨이 없어도 학습할 수 있는 이유는 [[self-supervised|텍스트 자체가 정답]]이기 때문이다. [[bpe]]가 이 텍스트로 vocabulary를 배우고, [[dataset]]이 이 텍스트를 잘라 (input, target) 쌍을 만든다.`,
});
c('sentiment-jsonl', '감성 분류 데이터', 'nsmc_sentiment_{train,val,test}.jsonl', {
  s: '한 줄에 {"text", "label"} 하나씩 담긴 분류용 train · val · test 파일.',
  d: `[[finetune]]에서 «load_sentiment_jsonl»로 읽어 «NSMCDataset»에 넣는다. 리뷰는 같은 길이로 [[padding-right|오른쪽에 <pad>를 채워]] batch로 묶인다.

test는 NSMC의 ratings_test.txt를 그대로 쓴다.`,
});

// ── 실행 규모 ──
c('run-scales', '실행 규모', 'Unit → Smoke → Light → Basic · configs.py', {
  s: '계산 하나를 검증한 뒤에야 데이터 · vocabulary · context를 단계적으로 넓힌다.',
  f: 'configs.py:11',
  d: `처음부터 큰 학습을 돌리면 버그인지 학습 부족인지 구분할 수 없다. 그래서 [[scale-unit]] → [[scale-smoke]] → [[scale-light]] → [[scale-basic]] 순서로 넓힌다.

- Smoke: 5천 자 · vocab 300 · context 32 · emb 64 · 2층
- Light: 10만 자 · vocab 1000 · context 64 · emb 128 · 2층
- Basic: 약 140만 자 · vocab 3000 · context 128 · emb 192 · 4층 · 6 head

규모마다 설정 · 실행 범위 · loss 변화 · 중단한 위치와 이유를 REPORT.md에 적는다. 모델과 토크나이저의 vocab 크기는 [[vocab-match]]로 반드시 맞춘다.`,
  code: String.raw`SMOKE_CONFIG = {
    "vocab_size": 300,
    "context_length": 32,
    "emb_dim": 64,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": False,
}`,
});
c('scale-unit', 'Unit', 'tests/ · 수십 token', {
  s: '손으로 확인 가능한 수십 token으로 핵심 계산 하나가 맞는지 본다.',
  d: `각 Day의 테스트(«pytest tests/test_bpe.py -v» 등)가 여기에 해당한다. GPU가 필요 없다.

예: «get_pair_counts([1, 2, 1, 2, 3])»가 «{(1, 2): 2, (2, 1): 1, (2, 3): 1}»인지, T=3 · D=2 attention을 [[attn-scores|손으로 계산]]한 값과 같은지.`,
});
c('scale-smoke', 'Smoke', '5천 자 · vocab 300 · context 32', {
  s: '전체 pipeline이 끝까지 연결되는지 확인하는 가장 작은 실제 실행 — 반드시 돌린다.',
  d: `제공된 «data/nsmc_bpe_vocab_smoke.json»(merge 40개)을 쓰면 [[bpe-train]]이 막혀도 진행할 수 있다.

drop_rate가 0.0이라 [[tiny-overfit]] 같은 디버깅에서 결과가 흔들리지 않는다. 처음 loss가 ln(300) ≈ 5.70 근처인지 본다 — [[init-loss]].`,
});
c('scale-light', 'Light', '10만 자 · vocab 1000 · context 64', {
  s: 'Smoke 통과 후 데이터 · vocabulary · context를 넓혀 변화를 관찰한다.',
  d: `Day 8에서 Light 사전 학습을 돌리고 그 backbone으로 [[finetune|감성 분류]]를 다시 학습한다. 5 epoch, batch 8, 학습률 3e-4.

제공된 Light vocabulary가 있다. Apple Silicon CPU 기준으로 직접 학습해도 약 12초다.`,
});
c('scale-basic', 'Basic', '약 140만 자 · vocab 3000 · context 128', {
  s: '여건이 허락하는 만큼 해 보는 가장 큰 규모 — GPU 권장.',
  d: `Python으로 pair 빈도를 매번 다시 세는 단순 [[bpe-train|BPE 학습]]은 여기서 느리다: vocabulary 학습 약 9분, encode 약 2~5분(Apple Silicon CPU 기준, Colab CPU는 더 느릴 수 있음).

학습한 vocabulary는 «data/nsmc_bpe_vocab_basic.json»에 저장해 재사용한다 — [[bpe-save-load]]. 끝까지 못 해도 괜찮고, 어디서 왜 멈췄는지를 기록한다.`,
});
c('vocab-match', 'vocab 크기 일치 검사', 'assert_vocab_match', {
  s: '모델 vocab_size와 토크나이저 어휘 수가 다르면 학습 전에 바로 멈춰 세운다.',
  f: 'configs.py:57',
  d: `둘이 어긋나면 조용히 망가진다.

- 모델이 더 크면: [[tok-emb]]의 일부 행이 영영 쓰이지 않는 죽은 파라미터가 된다.
- 모델이 더 작으면: 큰 token ID가 들어오는 순간 «IndexError: index out of range in self».

학습 셀 맨 앞에서 같은 규모(Smoke/Light/Basic)의 config와 vocabulary를 쓰는지 확인한다.`,
  code: String.raw`def assert_vocab_match(config: dict, tokenizer) -> None:
    n = len(tokenizer.id_to_token)
    if config["vocab_size"] != n:
        raise ValueError(
            f"모델 vocab_size({config['vocab_size']})와 tokenizer 어휘 수({n})가 다릅니다.\n" ...)`,
});

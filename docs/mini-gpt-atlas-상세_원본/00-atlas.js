// 00-atlas.js — mini GPT LLM 과제 구성도 지도: 설정과 범위
atlas({
  title: 'mini GPT 구성도',
  kicker: 'stack-diagram / NSMC 리뷰 텍스트 → token → Transformer → 다음 token · 감성 분류',
  note: '과제 문서와 gpt-lab-v2 저장소의 src/ 를 읽고 정리했다. TODO 함수의 정답 코드는 넣지 않았다 — 코드 조각은 제공 코드와 과제 문서에 있는 것만 옮겼다.',
  searchHint: '개념 검색 — 예: causal mask, stride, ln(V), out_head   ( / 키로 바로 입력 )',
  files: {
    'bpe.py': { id: 'bpe', path: 'src/bpe.py' },
    'dataset.py': { id: 'dataset', path: 'src/dataset.py' },
    'attention_practice.py': { id: 'attention', path: 'src/attention_practice.py' },
    'attention.py': { id: 'mha', path: 'src/attention.py' },
    'model.py': { id: 'gpt-model', path: 'src/model.py' },
    'train.py': { id: 'training', path: 'src/train.py' },
    'finetune.py': { id: 'finetune', path: 'src/finetune.py' },
    'configs.py': { id: 'run-scales', path: 'src/configs.py' },
    'utils.py': { id: 'shape-trace', path: 'src/utils.py' },
    'download_data.py': { id: 'download-data', path: 'download_data.py' },
  },
});

tree(`
mini-gpt :map #256
  nsmc-data :database #205
    nsmc-source =NSMC
    download-data :cloud
    lm-text :file
    sentiment-jsonl :table
    run-scales :gauge
      scale-unit =Unit
      scale-smoke =Smoke
      scale-light =Light
      scale-basic =Basic
      vocab-match :check
  bpe =BPE #285
    special-tokens :flag
    utf8-bytes :hash
    bpe-train :loop
    get-pair-counts :search
    merge-pair :link
    bpe-encode :code
    bpe-decode :swap
    bpe-walkthrough :pencil
    bpe-save-load :disk
  dataset :grid #315
    sliding-window :sliders
    next-token-shift :send
    stride :route
    last-start :flag
    dataloader :queue
  embedding :layers #340
    tok-emb :key
    pos-emb :pin
    emb-sum :zap
    drop-emb :filter
  attention :eye #25
    qkv =QKV
    attn-scores :grid
    causal-mask :lock
    scaling :scale
    softmax :filter
    attn-dropout :trash
    context-vec :box
  mha :people #55
    qkv-proj :cog
    head-split :grid
    mask-slice :stop
    sdpa-call :refresh
    head-merge :puzzle
    out-proj :send
    view-pitfall :warning
    why-multihead :layers
  block :stack #90
    pre-ln :layout
    layernorm :sliders
    feedforward :cpu
    gelu :zap
    drop-shortcut :trash
    shortcut :link
  gpt-model :chip #120
    trf-blocks :list
    final-norm :filter
    out-head :grid
    logits =logits
    model-config :cog
    shape-trace :search
  training :gauge #150
    calc-loss =CE
    flatten :list
    init-loss =ln_V
    tiny-overfit :check
    train-loop :loop
    eval-mode :eye
    checkpoint :disk
  generation :send #180
    context-crop :filter
    last-logits :pin
    greedy-argmax :flag
    append-token :link
    temp-topk :sliders
  finetune :swap #0
    freeze-params :lock
    head-swap :swap
    unfreeze-last :key
    padding-right :box
    last-nonpad :pin
    cls-loss :scale
    accuracy :check
  day1-llm :book #258
    decoder-only =GPT
    llm-next-token :send
    self-supervised :loop
    pretrain-finetune :layers
    day1-resources :eye
  workflow :folder #232
    git-branch :diff
    day-tests :check
    selfcheck :terminal
    report :file
    hints :book
    ai-policy :warning
    allowed-libs :shield
`);

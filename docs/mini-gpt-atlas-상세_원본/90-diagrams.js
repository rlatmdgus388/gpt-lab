// 90-diagrams.js — 구성도 배치

dia('mini-gpt', {
  rows: [
    'nsmc-data bpe       dataset   embedding  attention',
    '.         day1-llm  workflow  .          mha',
    '.         finetune  training  gpt-model  block',
    '.         .         .         generation .',
  ],
  edges: [
    'nsmc-data -> bpe : 리뷰 텍스트',
    'bpe -> dataset : token ID',
    'dataset -> embedding : (B, T)',
    'embedding -> attention : (B, T, C)',
    'attention -> mha : 재사용',
    'mha -> block : att',
    'block -> gpt-model : × n_layers',
    'gpt-model -> training : logits',
    'training -> finetune : backbone',
    'gpt-model ~> generation : 다음 token',
    'nsmc-data ..> finetune : 감성 라벨',
  ],
  groups: ['day1-llm workflow : 모든 Day의 바탕'],
  steps: [
    '[[download-data]]가 NSMC를 [[lm-text|사전 학습 텍스트]]와 [[sentiment-jsonl|감성 분류 데이터]]로 나눈다.',
    'Day 2: [[bpe-train]]이 자주 붙는 byte 쌍을 합쳐 vocabulary를 배우고, [[bpe-encode]]가 텍스트를 token ID로 바꾼다.',
    'Day 3: [[sliding-window]]가 ID 목록을 잘라 [[next-token-shift|한 칸 어긋난]] (input, target) 쌍을 만든다.',
    'Day 3·7: [[tok-emb]]와 [[pos-emb]]를 더해 (B, T, C) 벡터가 된다.',
    'Day 4: [[attn-scores]] → [[causal-mask]] → [[scaling]] → [[softmax]] → [[context-vec]].',
    'Day 5: [[head-split]] → Day 4 함수 → [[head-merge]] → [[out-proj]].',
    'Day 6: [[layernorm]] · [[feedforward]] · [[shortcut]]으로 [[block]] 하나를 완성한다.',
    'Day 7: [[gpt-model]]이 [[logits]]를 내고, [[calc-loss]]로 학습하며, [[generation|greedy 생성]]으로 문장을 이어 쓴다.',
    'Day 8: [[head-swap]]과 [[last-nonpad]]로 같은 backbone을 감성 분류에 재사용한다.',
  ],
  legend: { flow: '데이터 · 구현 순서', side: '사용', dash: '라벨 데이터' },
});

dia('nsmc-data', {
  rows: [
    'nsmc-source download-data lm-text          run-scales',
    '.           .             sentiment-jsonl  .',
  ],
  edges: [
    'nsmc-source -> download-data : TSV',
    'download-data -> lm-text : 리뷰만',
    'download-data ~> sentiment-jsonl : 리뷰 + 라벨',
    'lm-text -> run-scales : 앞부분만',
  ],
});

dia('run-scales', {
  rows: [
    'scale-unit scale-smoke scale-light scale-basic',
    '.          vocab-match .           .',
  ],
  edges: [
    'scale-unit -> scale-smoke : 통과하면',
    'scale-smoke -> scale-light : 통과하면',
    'scale-light -> scale-basic : 여건 되면',
    'scale-smoke ~> vocab-match : 먼저 검사',
  ],
});

dia('bpe', {
  rows: [
    'special-tokens  utf8-bytes     bpe-train        bpe-encode  bpe-decode',
    'bpe-walkthrough bpe-save-load  get-pair-counts  merge-pair  .',
  ],
  edges: [
    'special-tokens ..> utf8-bytes : 0~3 다음',
    'utf8-bytes -> bpe-train : byte ID',
    'bpe-train -> bpe-encode : merges 순서',
    'bpe-encode -> bpe-decode : round-trip',
    'bpe-train ~> get-pair-counts : 매 반복',
    'get-pair-counts ~> merge-pair : 최빈 pair',
    'merge-pair ~> bpe-encode : 재사용',
  ],
  groups: ['bpe-walkthrough bpe-save-load : 확인 · 재사용'],
});

dia('dataset', {
  rows: [
    'bpe-encode sliding-window    dataloader  embedding',
    'stride     next-token-shift  last-start  .',
  ],
  edges: [
    'bpe-encode -> sliding-window : token ID',
    'sliding-window -> dataloader : (input, target)',
    'dataloader -> embedding : (B, T)',
    'sliding-window ~> next-token-shift : 한 칸 밀기',
  ],
  groups: ['stride next-token-shift last-start : 창을 정하는 규칙'],
});

dia('embedding', {
  rows: [
    'dataloader tok-emb emb-sum drop-emb block',
    '.          .       pos-emb  .        .',
  ],
  edges: [
    'dataloader -> tok-emb : (B, T)',
    'tok-emb -> emb-sum : (B, T, C)',
    'pos-emb -> emb-sum : (T, C)',
    'emb-sum -> drop-emb',
    'drop-emb -> block : (B, T, C)',
  ],
});

dia('attention', {
  rows: [
    'qkv  attn-scores  causal-mask  scaling  softmax',
    '.    context-vec  .            .        attn-dropout',
  ],
  edges: [
    'qkv -> attn-scores : Q · Kᵀ',
    'attn-scores -> causal-mask : (…, T, T)',
    'causal-mask -> scaling : 미래 = -inf',
    'scaling -> softmax : ÷ √D',
    'softmax -> attn-dropout : weight',
    'attn-dropout -> context-vec : weight @ V',
    'qkv ~> context-vec : V !vh',
  ],
});

dia('mha', {
  rows: [
    'qkv-proj       head-split    sdpa-call   head-merge  out-proj',
    'why-multihead  view-pitfall  mask-slice  .           .',
  ],
  edges: [
    'qkv-proj -> head-split : (B, T, d_out)',
    'head-split -> sdpa-call : (B, H, T, D)',
    'sdpa-call -> head-merge : (B, H, T, D)',
    'head-merge -> out-proj : (B, T, d_out)',
    'mask-slice ~> sdpa-call : [:T, :T]',
    'view-pitfall ..> head-split : 주의',
  ],
});

dia('block', {
  rows: [
    'pre-ln  layernorm  mha          drop-shortcut  shortcut',
    '.       .          feedforward  .              .',
    '.       .          gelu         .              .',
  ],
  edges: [
    'pre-ln ..> layernorm : 순서',
    'layernorm -> mha : norm1',
    'mha -> drop-shortcut',
    'drop-shortcut -> shortcut : + 입력',
    'layernorm ~> feedforward : norm2 !vh',
    'feedforward ~> drop-shortcut !hv',
    'feedforward ~> gelu : 가운데',
  ],
});

dia('gpt-model', {
  rows: [
    'embedding  trf-blocks    final-norm  out-head  logits',
    '.          model-config  .           .         shape-trace',
  ],
  edges: [
    'embedding -> trf-blocks : (B, T, C)',
    'trf-blocks -> final-norm',
    'final-norm -> out-head',
    'out-head -> logits : (B, T, V)',
    'model-config ..> trf-blocks : n_layers',
    'shape-trace ..> logits : 확인',
  ],
});

dia('training', {
  rows: [
    'logits     calc-loss     train-loop  eval-mode',
    '.          flatten       checkpoint  .',
    'init-loss  tiny-overfit  .           .',
  ],
  edges: [
    'logits -> calc-loss : (B, T, V)',
    'calc-loss -> train-loop : loss',
    'train-loop ~> eval-mode : eval_freq',
    'calc-loss ~> flatten : 펼치기',
    'train-loop ..> checkpoint : epoch마다',
    'init-loss -> tiny-overfit : 다음 확인',
  ],
  groups: ['init-loss tiny-overfit : 학습 전 디버깅'],
});

dia('generation', {
  rows: [
    'context-crop  gpt-model  last-logits  greedy-argmax  .',
    '.             .          .            append-token   temp-topk',
  ],
  edges: [
    'context-crop -> gpt-model : 최근 token',
    'gpt-model -> last-logits : (B, T, V)',
    'last-logits -> greedy-argmax : (B, V)',
    'greedy-argmax -> append-token : (B, 1)',
    'append-token -> context-crop : 반복 !hv',
    'temp-topk ..> greedy-argmax : 대신 샘플링 !vh',
  ],
});

dia('finetune', {
  rows: [
    'training       freeze-params  head-swap    unfreeze-last',
    'padding-right  .              last-nonpad  cls-loss',
    '.              .              accuracy     .',
  ],
  edges: [
    'training -> freeze-params : backbone',
    'freeze-params -> head-swap',
    'head-swap -> unfreeze-last',
    'head-swap -> last-nonpad : (B, T, 2)',
    'padding-right ~> last-nonpad : 오른쪽 pad',
    'last-nonpad -> cls-loss : (B, 2)',
    'last-nonpad ~> accuracy : 평가',
  ],
  groups: ['freeze-params head-swap unfreeze-last : prepare_for_classification'],
});

dia('day1-llm', {
  rows: [
    'decoder-only    llm-next-token  self-supervised  pretrain-finetune',
    'day1-resources  .               .                .',
  ],
  edges: [
    'decoder-only -> llm-next-token : 구조',
    'llm-next-token -> self-supervised : 라벨 불필요',
    'self-supervised -> pretrain-finetune : 대량 학습',
  ],
});

dia('workflow', {
  rows: [
    'git-branch    day-tests  selfcheck  report',
    'allowed-libs  hints      ai-policy  .',
  ],
  edges: [
    'git-branch -> day-tests : 구현 후',
    'day-tests -> selfcheck',
    'selfcheck -> report : 기록',
    'day-tests ~> hints : 막히면',
    'hints ~> ai-policy : 그래도',
    'ai-policy ..> report : 기록 !hv',
  ],
});

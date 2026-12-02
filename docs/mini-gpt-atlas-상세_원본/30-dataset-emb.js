// 30-dataset-emb.js — Day 3 Dataset 과 Embedding

c('dataset', 'Next-token Dataset', 'Day 3 · GPTDatasetV1 · src/dataset.py', {
  s: '긴 token ID 목록을 고정 길이 창으로 잘라, 한 칸 어긋난 (input, target) 쌍을 만든다.',
  f: 'dataset.py:11',
  d: `GPT는 "지금까지의 token으로 다음 token을 맞히는" 모델이다. 그래서 정답(target)은 입력을 [[next-token-shift|한 칸 뒤로 민 것]]이고, 사람이 라벨을 붙일 필요가 없다 — [[self-supervised]].

직접 구현: «GPTDatasetV1.__init__»의 [[sliding-window]] 루프. «__len__», «__getitem__», [[dataloader]]는 제공된다. 구조는 교재 2.6과 같고, 토크나이저만 Day 2의 [[bpe]]를 넘긴다.`,
});
c('sliding-window', '슬라이딩 윈도', 'GPTDatasetV1.__init__ 루프 (TODO)', {
  s: '시작 위치를 stride씩 옮기며 max_length 길이의 input 조각과 target 조각을 잘라 담는다.',
  f: 'dataset.py:18',
  d: `«token_ids = [10, 11, 12, 13, 14]», «max_length = 3», «stride = 1»이면

- 시작 0: input «[10, 11, 12]» target «[11, 12, 13]»
- 시작 1: input «[11, 12, 13]» target «[12, 13, 14]»

시작 2는 target에 14 다음 칸이 필요하므로 만들 수 없다 — [[last-start]]. 각 조각은 torch.tensor로 바꿔 «self.input_ids», «self.target_ids»에 넣는다.`,
});
c('next-token-shift', 'input · target 한 칸 shift', 'target = input shifted by 1', {
  s: 'target[i]는 input[i] 바로 다음 token이다 — 한 창에서 T개의 예측 문제가 동시에 생긴다.',
  d: `길이 T 창 하나에는 "첫 token 다음은?", "두 token 다음은?" … 처럼 T개의 문제가 들어 있다. [[causal-mask]]가 위치 i가 i 이후를 못 보게 막아 주기 때문에 이 T개를 한 번의 forward로 함께 학습할 수 있다.

[[calc-loss]]는 (B, T)개의 위치 각각에서 vocabulary 전체 중 정답 token의 확률을 높이도록 cross entropy를 계산한다.`,
});
c('stride', 'stride', '시작 위치 간격', {
  s: '다음 창의 시작 위치를 몇 칸 옮길지 — 창끼리 얼마나 겹칠지를 정한다.',
  d: `- «stride = 1»: 거의 모든 위치에서 창이 시작된다. 샘플은 많지만 서로 매우 비슷하다.
- «stride = max_length»: 창이 겹치지 않는다. 데이터를 한 번씩만 본다.

교재와 같이 stride가 작을수록 겹침이 많아 과적합 위험이 커진다. 시작 위치는 0, stride, 2·stride, … 이다.`,
});
c('last-start', '마지막 시작 위치', 'start + max_length < len', {
  s: 'target이 한 칸 더 필요하므로, 마지막 창에서도 시작 + max_length 위치의 token이 있어야 한다.',
  d: `이 조건을 놓치면 마지막 target이 짧아져 tensor 길이가 어긋나거나, 반대로 만들 수 있는 창 하나를 빠뜨린다. 테스트는 샘플 개수로 이것을 확인한다.

Smoke처럼 텍스트가 짧고 context가 길면 창이 하나도 안 나올 수 있다 — 그러면 [[dataloader]]가 비어 [[train-loop]]가 돌지 않는다.`,
});
c('dataloader', 'DataLoader', 'create_dataloader_v1 (제공)', {
  s: 'Dataset 샘플을 batch로 묶어 (B, T) 모양의 input · target tensor로 내준다.',
  f: 'dataset.py:40',
  d: `«drop_last=True»라서 마지막 덜 찬 batch는 버린다. train은 «shuffle=True», 평가에서는 순서를 고정하는 것이 보통이다.

출력 (B, T) 정수 tensor가 [[embedding]]의 입력이다.`,
  code: String.raw`def create_dataloader_v1(txt, tokenizer, batch_size=4, max_length=256, stride=128,
                         shuffle=True, drop_last=True, num_workers=0):
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      drop_last=drop_last, num_workers=num_workers)`,
});

// ── Embedding ──
c('embedding', 'token · position Embedding', 'Day 3 관찰 · Day 7 GPTModel 안', {
  s: '정수 ID를 학습 가능한 벡터로 바꾸고, 위치 벡터를 더해 "무엇이 어디에 있는지"를 함께 담는다.',
  d: `ID 자체에는 크기 · 거리의 뜻이 없다(ID 300이 ID 299와 비슷한 뜻은 아니다). 그래서 ID마다 C차원 벡터를 하나씩 두고 학습으로 의미를 채운다 — [[tok-emb]].

attention은 순서를 모르는 계산이라 위치 정보를 따로 넣어야 한다 — [[pos-emb]]. 둘을 [[emb-sum|더한 것]]이 Transformer의 입력이다.

Day 3 노트북에서 nn.Embedding으로 직접 더해 보고, 실제 계산은 Day 7 [[gpt-model]]의 forward에서 한다.`,
});
c('tok-emb', 'token embedding', 'nn.Embedding(vocab_size, emb_dim) · tok_emb', {
  s: 'token ID 하나를 표의 한 행(C차원 벡터)으로 찾아 바꾼다 — (B, T) → (B, T, C).',
  f: 'model.py:94',
  d: `one-hot 벡터에 행렬을 곱한 것과 같지만, 실제로는 표에서 행을 꺼내는 연산이다. 행 수가 vocab_size이므로 [[vocab-match]]가 어긋나면 여기서 «IndexError»가 난다.

같은 token은 문장 어디에 있든 같은 벡터를 받는다. 그래서 [[pos-emb]]가 필요하다.`,
});
c('pos-emb', 'position embedding', 'nn.Embedding(context_length, emb_dim) · pos_emb', {
  s: '위치 0..T-1마다 학습 가능한 벡터를 하나씩 두어 순서 정보를 준다 — (T) → (T, C).',
  f: 'model.py:95',
  d: `위치 인덱스는 «torch.arange(T, device=in_idx.device)»처럼 **입력과 같은 device**에 만든다. 안 그러면 GPU에서 오류가 난다.

행이 context_length개뿐이라 그보다 긴 입력은 넣을 수 없다. 그래서 [[context-crop|생성]]에서는 뒤쪽 context_size개만 자르고, [[finetune]]에서는 리뷰 max_length를 context_length 이하로 둔다.`,
});
c('emb-sum', '두 embedding 더하기', 'broadcasting (B,T,C) + (T,C)', {
  s: '(B, T, C) token 벡터에 (T, C) 위치 벡터를 브로드캐스팅으로 더해 batch 전체에 같은 위치 정보를 준다.',
  d: `shape 흐름:

- input IDs (B, T)
- token embedding (B, T, C)
- position index (T) → position vector (T, C)
- 합 (B, T, C)

이어 붙이지(concat) 않고 더하므로 C는 그대로다. shape는 계산 흐름을 검증하는 수단이지 암기 대상이 아니다.`,
});
c('drop-emb', 'embedding dropout', 'drop_emb · drop_rate', {
  s: '학습 중 embedding 합의 일부 값을 무작위로 0으로 만들어 과적합을 줄인다.',
  f: 'model.py:96',
  d: `Smoke는 drop_rate 0.0, Light · Basic은 0.1이다. «model.eval()»에서는 꺼진다 — [[eval-mode]].

결과가 [[trf-blocks]]의 첫 블록으로 들어간다.`,
});

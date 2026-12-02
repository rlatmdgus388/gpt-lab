// 40-attention.js — Day 4 single-head attention, Day 5 multi-head attention

c('attention', 'Scaled dot-product attention', 'Day 4 · src/attention_practice.py', {
  s: '각 token이 다른 token을 얼마나 참고할지 점수를 매기고, 그 비율로 정보를 섞어 새 벡터를 만든다.',
  f: 'attention_practice.py:13',
  d: `한 token의 의미는 주변 token에 따라 달라진다("배가 아프다" vs "배를 탔다"). attention은 [[qkv|query와 key]]의 내적으로 관련도를 재고, 그 비율로 [[context-vec|value를 가중합]]한다.

계산 순서(교재와 같은 변수 이름): [[attn-scores]] → [[causal-mask]] → [[scaling]] → [[softmax]] → [[attn-dropout]] → [[context-vec]]. 반환은 «(context_vec, attn_weights)».

교재의 SelfAttention_v2 · CausalAttention은 Q·K·V projection까지 포함한 클래스지만, 이 과제는 Day 5에서 재사용하려고 score부터 가중합까지만 «scaled_dot_product_attention» 함수로 분리했다. 직접 구현하는 TODO이며, multi-head reshape는 넣지 않는다.`,
});
c('qkv', 'Query · Key · Value', 'queries, keys, values (…, T, D)', {
  s: '같은 입력을 세 가지 역할 — 찾는 것(Q), 찾아지는 표지(K), 건네줄 내용(V) — 로 투영한 벡터.',
  d: `Day 4 함수에서는 이미 W_query · W_key · W_value를 거친 값이 들어온다고 가정한다. 투영 자체는 Day 5의 [[qkv-proj]]가 한다.

Day 4에서는 (B, T, D)로 연습하지만 Day 5에서는 같은 함수에 (B, H, T, D)가 들어온다. 그래서 **마지막 두 축(T, D)만** 써야 한다 — 축 번호를 -1, -2처럼 뒤에서부터 지정한다.`,
});
c('attn-scores', 'attention score', 'attn_scores = queries @ keysᵀ', {
  s: 'query와 모든 key의 내적으로 (T, T) 관련도 표를 만든다 — 행은 묻는 token, 열은 참고할 token.',
  d: `행 i, 열 j는 "token i가 token j를 얼마나 보고 싶은가"다. keys는 마지막 두 축을 바꿔(transpose) 곱한다. 다른 축을 바꾸면 score shape가 틀린다.

T=3, D=2 같은 작은 tensor로 손계산한 값과 코드 결과를 비교하는 것이 Day 4의 첫 확인이다.`,
});
c('causal-mask', 'causal mask', 'torch.triu(..., diagonal=1) · True = 가림', {
  s: '미래 위치(대각선 위쪽)의 score를 softmax 전에 -inf로 채워, 각 token이 자기와 과거만 보게 한다.',
  d: `학습 때는 정답 문장이 통째로 들어오므로, 막지 않으면 위치 i가 정답인 i+1번째 token을 그대로 베낄 수 있다. 그러면 loss는 낮지만 [[generation|생성]]할 때는 미래가 없어 무너진다.

- mask는 bool tensor, **True인 칸이 가릴 위치**다. 반대로 쓰면 미래 weight 테스트가 잡는다.
- 대각선(자기 자신)은 가리지 않는다.
- -inf는 softmax 뒤 정확히 0이 된다.

이 불변조건 덕분에 한 창의 T개 예측을 동시에 학습할 수 있다 — [[next-token-shift]]. Day 5에서는 [[mask-slice]]로 넘긴다.`,
  code: String.raw`# MultiHeadAttention.__init__ (제공) — 미래 위치가 1인 상삼각 행렬
self.register_buffer(
    "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))`,
});
c('scaling', 'scaling ÷ √D', 'attn_scores / D ** 0.5', {
  s: 'score를 √D로 나눠, 차원이 커져도 softmax가 한 칸에만 쏠리지 않게 한다.',
  d: `D개 성분의 내적은 D가 커질수록 값의 크기(분산)가 커진다. 큰 값이 softmax에 들어가면 거의 one-hot이 되어 gradient가 아주 작아진다.

√D로 나누면 분산이 대략 1로 유지된다. 빼먹으면 scaling 테스트가 잡는다. 과제 문서의 식은 «softmax(mask(attn_scores) / sqrt(D))» — -inf는 나눠도 -inf다.`,
});
c('softmax', 'softmax', 'key 방향(마지막 축) 정규화', {
  s: '각 행의 score를 0~1 사이, 합이 1인 attention weight로 바꾼다.',
  d: `softmax 축은 **마지막 축(key 방향)**이다. 다른 축으로 하면 행 합이 1이 아니게 된다 — 테스트가 행 합을 확인한다.

반환하는 «attn_weights»는 softmax 직후, [[attn-dropout]] 적용 전 값이다.`,
});
c('attn-dropout', 'attention dropout', 'dropout(attn_weights)', {
  s: '가중합에 쓰는 weight에만 dropout을 적용한다 — 반환하는 weight는 dropout 전 값.',
  d: `특정 token 하나에 과하게 의존하지 않게 한다. Day 5에서는 «self.dropout»을 Day 4 함수에 넘겨 적용하고, 넘기지 않으면 attention dropout 테스트에서 잡힌다.`,
});
c('context-vec', 'context vector', 'context_vec = attn_weights @ values', {
  s: 'weight 비율대로 value 벡터들을 섞은 결과 — 주변 문맥이 반영된 token 표현 (…, T, D).',
  d: `행 i의 결과는 "token i가 참고한 token들의 value를 weight만큼 섞은 것"이다. causal mask 덕분에 미래 value는 weight 0으로 섞이지 않는다.

Day 5에서는 head마다 이것이 나온 뒤 [[head-merge|다시 합쳐진다]].`,
});

// ── Day 5 MHA ──
c('mha', 'Causal Multi-Head Attention', 'Day 5 · MultiHeadAttention.forward', {
  s: 'feature를 여러 head로 나눠 attention을 동시에 계산하고 다시 합쳐, 서로 다른 관계를 함께 본다.',
  f: 'attention.py:19',
  d: `score · mask · softmax는 Day 4 함수가 이미 처리한다 — [[sdpa-call]]. Day 5에서 새로 익힐 것은 [[head-split]] · [[head-merge]]와 projection이다.

순서: [[qkv-proj]] (B, T, d_out) → [[head-split]] (B, H, T, D) → [[mask-slice]] → [[sdpa-call]] → [[head-merge]] (B, T, d_out) → [[out-proj]].

생성자(W_query · W_key · W_value · out_proj · mask buffer)는 교재 3.6.2와 같이 제공된다. forward에는 «causal_mask»(mask 끄고 비교)와 «return_attention_weights»(head별 weight 확인) 인자가 추가되어 있다. «d_out % num_heads == 0»이어야 한다.`,
  code: String.raw`        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)`,
});
c('qkv-proj', 'Q·K·V projection', 'W_query · W_key · W_value', {
  s: '입력 x (B, T, d_in)를 세 Linear로 각각 투영해 queries · keys · values (B, T, d_out)를 만든다.',
  f: 'attention.py:27',
  d: `세 행렬은 따로 학습된다. 같은 token이라도 "찾을 때"와 "찾아질 때"와 "건네줄 때"의 표현이 달라야 하기 때문이다. qkv_bias는 기본 False.

projection의 gradient가 흐르는지 테스트가 확인한다 — 계산 graph가 끊기지 않았는지 보는 것이다.`,
});
c('head-split', 'head 분리', '(B, T, d_out) → (B, H, T, D)', {
  s: '각 token의 d_out개 feature를 H개 구간(각 D개)으로 나눈 뒤, head 축을 T 앞으로 옮긴다.',
  d: `두 단계다: 마지막 축을 (H, D)로 나누고 → head 축과 T 축의 자리를 바꾼다. 그래야 Day 4 함수가 마지막 두 축 (T, D)로 head마다 독립 계산을 한다.

곧바로 (B, H, T, D)로 view하면 shape는 맞지만 틀린다 — [[view-pitfall]].`,
});
c('mask-slice', 'mask 자르기', 'self.mask.bool()[:T, :T]', {
  s: 'context_length 크기로 등록된 mask에서 입력 길이 T만큼만 잘라 bool로 바꿔 넘긴다.',
  d: `입력은 context_length보다 짧을 수 있다. 자르지 않으면 (T, T) score와 shape가 맞지 않는다.

«causal_mask=False»이면 mask 없이 계산해, mask가 있을 때와 미래 weight가 어떻게 다른지 비교할 수 있다. 원리는 [[causal-mask]].`,
});
c('sdpa-call', 'Day 4 함수 재사용', 'scaled_dot_product_attention(…, dropout=self.dropout)', {
  s: '(B, H, T, D) 입력을 그대로 Day 4 함수에 넣어 모든 head를 한 번에 계산한다.',
  d: `Day 4 함수가 마지막 두 축만 쓰도록 만들었기 때문에 앞쪽 차원이 (B)든 (B, H)든 상관없다. 결과는 context_vec (B, H, T, D), attn_weights (B, H, T, T).

테스트는 4차원 입력 결과가 head를 하나씩 계산한 결과와 같은지도 본다. 계산 내용은 [[attention]].`,
});
c('head-merge', 'head 결합', '(B, H, T, D) → (B, T, d_out)', {
  s: 'head 분리의 역순으로, 축을 되돌린 뒤 H개 head 결과를 이어 붙여 d_out 차원으로 만든다.',
  d: `축을 바꾼 tensor는 메모리 배치가 연속이 아니다. 그 상태에서 바로 view하면 «RuntimeError»가 난다 — 연속 메모리로 만든 뒤 모양을 바꾸거나 reshape를 쓴다.

결합 뒤 [[out-proj]]가 head들의 정보를 섞는다.`,
});
c('out-proj', '출력 projection', 'out_proj · Linear(d_out, d_out)', {
  s: '이어 붙인 head 결과를 한 번 더 선형 변환해 head 사이 정보를 섞는다.',
  f: 'attention.py:30',
  d: `head 결합만으로는 각 head의 결과가 구간별로 따로 놓여 있을 뿐이다. out_proj가 이를 하나의 표현으로 섞는다.

«return_attention_weights=False»이면 context_vec만, True이면 «(context_vec, attn_weights)»를 반환한다. 결과는 [[block]]의 shortcut에 더해진다.`,
});
c('view-pitfall', 'view 함정', 'shape는 맞는데 값이 섞임', {
  s: '(B, T, d_out)을 곧바로 (B, H, T, D)로 view하면 서로 다른 token의 feature가 한 head에 섞인다.',
  d: `view는 메모리를 앞에서부터 다시 자를 뿐이다. (B, T, d_out)의 메모리 순서는 token 0의 모든 feature, token 1의 모든 feature, … 이므로, 이를 (H, T, D)로 자르면 head 0의 "T개 token"이 실제로는 token 0~(T/H)의 feature 조각이 된다.

shape 확인만으로는 못 잡는 버그라서 테스트가 head 분리 결과의 값을 직접 비교한다. shape는 필요조건이지 충분조건이 아니다.`,
});
c('why-multihead', '왜 여러 head인가', 'multiple representation subspaces', {
  s: '한 head는 weight 분포가 하나뿐이라, 여러 head로 문법 · 의미 · 거리 같은 다른 관계를 동시에 본다.',
  d: `총 차원 d_out은 같게 두고 H개로 나누므로 계산량은 single-head와 비슷하다. Smoke · Light는 4 head, Basic은 6 head다.

«return_attention_weights=True»로 head마다 weight를 꺼내 보면 head별로 다른 위치를 보는지 관찰할 수 있다. 어떤 head는 바로 앞 token, 어떤 head는 문장 처음을 보는 식이다(작은 모델에서는 패턴이 흐릿할 수 있다).`,
});

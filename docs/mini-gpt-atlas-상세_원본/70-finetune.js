// 70-finetune.js — Day 8 감성 분류 미세 튜닝

c('finetune', '감성 분류 미세 튜닝', 'Day 8 · src/finetune.py', {
  s: '다음 token을 예측하던 backbone을 그대로 두고 머리만 2-class로 바꿔, 리뷰가 긍정인지 부정인지 분류한다.',
  f: 'finetune.py:87',
  d: `사전 학습으로 리뷰 문장의 패턴을 익힌 [[trf-blocks|몸통]]은 재사용하고, 작은 라벨 데이터([[sentiment-jsonl]])로 일부만 다시 학습한다 — [[pretrain-finetune]].

흐름: review IDs (B, T) → GPTModel([[head-swap|out_head 교체]]) → logits (B, T, 2) → [[last-nonpad]] → (B, 2) → [[cls-loss]] · [[accuracy]].

직접 구현: [[freeze-params|prepare_for_classification]], [[last-nonpad|last_token_logits]]. 데이터 준비 · NSMCDataset · 정확도 · 학습 루프 · classify_review는 제공된다. 교재는 스팸 문자와 OpenAI GPT-2 가중치를 쓰지만, 이 과제는 직접 사전 학습한 backbone을 쓴다. 정확도 임계값은 없다.`,
});
c('freeze-params', '전체 동결', 'requires_grad=False · prepare_for_classification (TODO)', {
  s: '먼저 모든 parameter의 gradient를 끈다 — 사전 학습에서 배운 것을 작은 데이터가 망가뜨리지 않게.',
  f: 'finetune.py:87',
  d: `prepare_for_classification의 1단계다(교재 6.5). 라벨 데이터가 작으면 전체를 학습할 때 과적합되거나 사전 학습 지식을 잊기 쉽다. 학습할 parameter가 줄어 빠르기도 하다.

그다음 [[head-swap]] → [[unfreeze-last]] 순서로 일부만 다시 연다. 선택 심화로 동결 vs 전체 미세 튜닝의 gradient 차이를 비교해 볼 수 있다.`,
});
c('head-swap', 'out_head 교체', 'Linear(emb_dim, num_classes)', {
  s: 'vocab_size개 점수를 내던 out_head를 2개 점수(부정 · 긍정)를 내는 새 Linear로 바꿔 끼운다.',
  d: `emb_dim은 기존 [[out-head]]의 입력 크기에서 얻는다. 새로 만든 Linear는 기본적으로 학습 가능하므로 따로 열 필요가 없다.

교체하면 이 모델로는 더 이상 다음 token을 [[generation|생성]]할 수 없다. 출력이 (B, T, V)가 아니라 (B, T, 2)이기 때문이다.`,
});
c('unfreeze-last', '마지막 블록 · final_norm 학습', 'trf_blocks[-1] · final_norm', {
  s: '출력에 가장 가까운 마지막 TransformerBlock과 final_norm만 다시 학습 가능하게 연다.',
  d: `앞쪽 층은 일반적인 언어 패턴을, 뒤쪽 층은 과제에 특화된 표현을 담는 경향이 있다. 그래서 끝부분만 조금 고쳐 분류에 맞춘다(교재 6.5와 같은 선택).

학습 대상: 새 [[head-swap|out_head]] + 마지막 [[block]] + [[final-norm]]. «utils.count_parameters»로 학습 가능한 parameter 수가 줄었는지 확인할 수 있다.`,
});
c('padding-right', '오른쪽 padding', 'NSMCDataset · pad_token_id=0', {
  s: '길이가 다른 리뷰를 batch로 묶으려고 뒤쪽을 <pad>(ID 0)로 채운다.',
  f: 'finetune.py:62',
  d: `max_length를 주면 그보다 긴 리뷰는 잘라내고, 짧은 리뷰는 오른쪽에 pad를 붙인다. max_length는 backbone의 context_length 이하로 둔다 — [[pos-emb]]가 그만큼만 위치를 안다.

문제: 교재처럼 마지막 위치 «[:, -1, :]»를 쓰면 짧은 리뷰는 **padding 자리의 출력**을 읽게 된다 → [[last-nonpad]].`,
  code: String.raw`        if max_length is None:
            self.max_length = self._longest_encoded_length()
        else:
            self.max_length = max_length
            self.encoded_texts = [t[:self.max_length] for t in self.encoded_texts]
        self.encoded_texts = [t + [pad_token_id] * (self.max_length - len(t))
                              for t in self.encoded_texts]`,
});
c('last-nonpad', '마지막 non-pad 위치', 'last_token_logits (TODO)', {
  s: '샘플마다 padding이 아닌 마지막 유효 token 위치의 logits만 골라 (B, T, 2) → (B, 2)로 만든다.',
  f: 'finetune.py:103',
  d: `**왜 마지막인가**: GPT는 [[causal-mask|causal]]이라 위치 i는 0..i만 본다. 문장 전체를 본 유일한 위치가 마지막 유효 token이다.

**왜 [:, -1, :]가 아닌가**: 뒤쪽이 <pad>면 padding 자리를 읽게 되어, 같은 문장인데 padding 길이만 달라도 결과가 바뀐다. 테스트가 이것을 잡는다.

단계: model 출력 (B, T, 2) → 샘플마다 마지막 유효 위치 (B,) → 그 위치의 logits (B, 2). padding은 오른쪽에 있고, 모두 pad인 샘플은 위치 0을 쓴다.`,
});
c('cls-loss', '분류 loss', 'finetune.calc_loss_batch (제공)', {
  s: '고른 (B, 2) logits와 (B,) 라벨로 cross entropy를 계산한다.',
  f: 'finetune.py:145',
  d: `Day 7의 [[calc-loss]]와 이름은 같지만 다른 함수다. 펼칠 필요 없이 이미 (N, 클래스 수) · (N,) 모양이다. 학습 전 loss는 ln(2) ≈ 0.69 근처다.

학습 루프 «train_classifier_simple»은 [[train-loop]]과 같은 zero_grad → loss → backward → step 구조이고, epoch마다 [[accuracy]]를 출력한다.`,
  code: String.raw`def calc_loss_batch(input_batch, target_batch, model, device, pad_token_id=0):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = last_token_logits(model, input_batch, pad_token_id)
    return torch.nn.functional.cross_entropy(logits, target_batch)`,
});
c('accuracy', '정확도 · 리뷰 분류', 'calc_accuracy_loader · classify_review (제공)', {
  s: '(B, 2) logits에서 큰 쪽을 예측 라벨로 골라 맞힌 비율을 재고, 새 리뷰 하나를 "긍정"/"부정"으로 판정한다.',
  f: 'finetune.py:125',
  d: `평가에서는 [[eval-mode|model.eval()과 no_grad]]를 쓴다. «classify_review»는 리뷰를 encode → padding → [[last-nonpad]] → argmax 순서로 처리해 «"긍정"»(1) 또는 «"부정"»(0)을 돌려준다.

NSMC는 긍정 · 부정이 거의 반반이라 50%가 찍기 수준이다. 정확도 임계값은 없으며, Smoke backbone과 Light backbone의 차이를 관찰하고 기록하는 것이 목적이다.`,
  code: String.raw`            with torch.no_grad():
                logits = last_token_logits(model, input_batch, pad_token_id)
            predicted_labels = torch.argmax(logits, dim=-1)
            num_examples += predicted_labels.shape[0]
            correct_predictions += (predicted_labels == target_batch).sum().item()`,
});

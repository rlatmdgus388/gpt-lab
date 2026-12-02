// 60-train-gen.js — Day 7 loss · 학습 · 생성

c('training', 'next-token 사전 학습', 'Day 7 · src/train.py', {
  s: 'logits와 한 칸 밀린 target으로 cross entropy를 재고, 그 gradient로 모든 parameter를 조금씩 고친다.',
  f: 'train.py:84',
  d: `직접 구현은 [[calc-loss]] 하나(2줄)이고, 학습 루프 · 평가 · checkpoint · sampling · plot은 제공된다.

검증 순서:

- 1) 학습 전 loss가 [[init-loss|ln(vocab_size)]] 근처인지
- 2) 작은 batch 하나로 [[tiny-overfit]] — loss가 뚜렷이 떨어지는지
- 3) Smoke 데이터로 짧은 학습이 끝까지 도는지
- 4) [[generation|greedy 생성]]이 context window를 넘지 않는지

Light · Basic 사전 학습은 Day 8에서 한다. loss 변화와 생성 예시는 바로 REPORT.md에 적는다(Colab이 끊기면 사라진다).`,
});
c('calc-loss', 'next-token cross entropy', 'train.calc_loss_batch (TODO)', {
  s: '모든 위치에서 정답 token에 준 확률의 -log를 평균 낸 값 — 작을수록 다음 token을 잘 맞힌다.',
  f: 'train.py:28',
  d: `logits (B, T, V), target (B, T). [[logits]]는 softmax 없이 그대로 넘긴다.

F.cross_entropy는 (N, 클래스 수) 점수와 (N,) 정답을 기대하므로 모양을 맞춰야 한다 — [[flatten]].

[[finetune]]에도 같은 이름 «calc_loss_batch»가 있지만 다른 함수다(그쪽은 제공되며, 마지막 non-pad 위치의 (B, 2) logits와 라벨로 계산한다).`,
  code: String.raw`def calc_loss_batch(input_batch, target_batch, model, device):
    # TODO (2줄): 한 batch의 next-token cross entropy  (교재 5.1.2)
    #   logits  (B, T, vocab_size) = model(input_batch)
    #   target  (B, T)
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    raise NotImplementedError("calc_loss_batch를 구현하세요.")`,
});
c('flatten', 'batch · 시간 축 펼치기', 'flatten(0, 1) · flatten()', {
  s: '(B, T, V) logits와 (B, T) target을 (B·T, V)와 (B·T)로 펼쳐, 위치 하나를 샘플 하나처럼 다룬다.',
  d: `next-token 학습에서는 B개 문장의 T개 위치가 모두 독립된 분류 문제다. 그래서 두 축을 하나로 합쳐 B·T개 샘플로 만든다.

logits와 target을 **같은 순서로** 펼쳐야 위치가 짝지어진다. 순서가 어긋나면 loss가 [[init-loss|ln(V)]]와 크게 달라지거나 학습이 안 된다.`,
});
c('init-loss', '초기 loss ≈ ln V', 'ln(300)≈5.70 · ln(1000)≈6.91 · ln(3000)≈8.01', {
  s: '학습 전 모델은 거의 균등하게 찍으므로, loss는 -log(1/V) = ln(V) 근처여야 한다.',
  d: `무작위 초기화 모델은 V개 후보에 비슷한 확률(약 1/V)을 준다. 정답 확률이 1/V이면 cross entropy는 ln(V).

- Smoke(V=300): 약 5.70
- Light(V=1000): 약 6.91
- Basic(V=3000): 약 8.01

크게 다르면 [[flatten]] 순서, softmax를 미리 적용했는지, [[vocab-match]]를 의심한다. 계산 하나로 버그 여러 개를 거르는 가장 싼 검사다.`,
});
c('tiny-overfit', 'tiny-batch overfit', '작은 batch 하나 반복', {
  s: '작은 batch 하나만 반복 학습해 loss가 뚜렷이 떨어지는지 보는 디버깅 절차 — 좋은 모델을 만드는 실험이 아니다.',
  d: `몇 문장을 외우지도 못한다면 token shift → [[gpt-model]] → [[calc-loss]] → backward 중 어딘가에서 계산 graph나 gradient가 끊긴 것이다.

반대로 이걸 통과해도 일반화 성능은 보장되지 않는다. 연결이 되었는지만 알려 준다.`,
});
c('train-loop', '학습 루프', 'train_model_simple (제공)', {
  s: 'batch마다 gradient 초기화 → loss → backward → (clipping) → step을 반복하고, 주기적으로 평가한다.',
  f: 'train.py:84',
  d: `이 순서를 코드에서 찾아 설명할 수 있어야 한다.

- «optimizer.zero_grad()»: 이전 step의 gradient가 누적되지 않게 비운다.
- «loss.backward()»: 모든 parameter의 gradient를 계산한다.
- «clip_grad_norm_»: gradient 크기를 grad_clip(1.0) 이하로 자른다(부록 D.3). 갑자기 튀는 update를 막는다.
- «optimizer.step()»: gradient 방향으로 parameter를 갱신한다.

eval_freq step마다 [[eval-mode|평가]]하고, epoch마다 샘플 문장을 생성하고 [[checkpoint]]를 저장한다.`,
  code: String.raw`        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()                                  # 이전 step의 gradient 초기화
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()                                        # gradient 계산
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()                                       # parameter 갱신
            tokens_seen += input_batch.numel()
            global_step += 1`,
});
c('eval-mode', '평가 모드', 'model.eval() · torch.no_grad() · model.train()', {
  s: '평가할 때는 dropout을 끄고 gradient 기록을 멈춘 뒤, 끝나면 학습 모드로 되돌린다.',
  f: 'train.py:63',
  d: `- «model.eval()»: [[drop-emb|dropout]]이 꺼져 같은 입력에 같은 출력이 나온다.
- «torch.no_grad()»: 계산 graph를 만들지 않아 메모리 · 시간을 아낀다.
- «model.train()»: 평가 후 학습을 계속하려면 반드시 되돌린다. 안 그러면 이후 학습에서 dropout이 꺼진 채로 돈다.

train loss와 val loss의 간격이 벌어지면 과적합 신호다.`,
  code: String.raw`def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss`,
});
c('checkpoint', 'checkpoint', 'save_checkpoint · load_checkpoint', {
  s: 'model과 optimizer 상태를 함께 저장해, 런타임이 끊겨도 학습을 이어 가거나 backbone을 재사용한다.',
  f: 'train.py:165',
  d: `Colab 런타임이 끊기면 data/와 checkpoint 파일이 사라진다. optimizer 상태(AdamW의 moment)까지 저장해야 이어서 학습할 때 처음처럼 흔들리지 않는다.

Day 8에서는 Light 사전 학습 checkpoint를 불러 [[finetune]]의 backbone으로 쓴다. checkpoint 파일은 commit하지 않는다.`,
  code: String.raw`def save_checkpoint(model, optimizer, path):
    torch.save({"model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict() if optimizer else None}, path)`,
});

// ── 생성 ──
c('generation', 'greedy 생성', 'Day 7 · generate_text_simple (TODO)', {
  s: '마지막 위치의 예측에서 가장 점수가 높은 token을 골라 이어 붙이기를 원하는 길이만큼 반복한다.',
  f: 'model.py:117',
  d: `GPT는 한 번에 한 token씩 만드는 **자기 회귀(autoregressive)** 모델이다. 방금 만든 token이 다음 입력의 일부가 된다.

반복마다: [[context-crop]] → 모델 → [[last-logits]] → [[greedy-argmax]] → [[append-token]]. 입력 (B, T) → 출력 (B, T + max_new_tokens).

gradient가 필요 없으므로 «torch.no_grad()»로 감싼다. temperature · top-k를 붙인 확장판 «generate()»는 제공된다 — [[temp-topk]]. 작은 모델의 생성 문장이 어색한 것은 정상이다.`,
});
c('context-crop', 'context window 자르기', 'idx[:, -context_size:]', {
  s: '지금까지의 token 중 뒤쪽 context_size개만 모델에 넣는다.',
  d: `[[pos-emb]]는 context_length개 위치만 알고 있다. 생성이 길어져 이를 넘으면 위치 표를 벗어나 오류가 난다. 그래서 오래된 앞부분을 버리고 최근 것만 본다.

검증 순서 4번 "context window를 넘지 않는지"가 바로 이것이다.`,
});
c('last-logits', '마지막 위치만', 'logits[:, -1, :] → (B, V)', {
  s: '(B, T, V) logits 중 마지막 위치의 행만 꺼낸다 — 이것이 "다음 token" 예측이다.',
  d: `앞 위치들의 logits는 이미 아는 token들의 예측이라 생성에는 필요 없다. 학습 때는 T개 위치 전부를 [[calc-loss|loss]]에 썼지만, 생성 때는 마지막 하나만 쓴다.

[[causal-mask]] 덕분에 마지막 위치는 입력 전체를 본 유일한 위치다 — [[last-nonpad]]와 같은 이유다.`,
});
c('greedy-argmax', 'greedy 선택', 'argmax · keepdim → (B, 1)', {
  s: '점수가 가장 높은 token 하나를 고른다 — 무작위성이 없어 같은 입력엔 늘 같은 결과.',
  d: `softmax는 순서를 바꾸지 않으므로 logits에 바로 argmax를 해도 결과가 같다. 이어 붙이려면 (B, 1) 모양을 유지해야 한다.

greedy는 같은 구절을 반복하기 쉽다. 다양성이 필요하면 [[temp-topk]].`,
});
c('append-token', '이어 붙이기', 'torch.cat((idx, idx_next), dim=1)', {
  s: '고른 token을 시간 축 뒤에 붙여 다음 반복의 입력으로 쓴다.',
  d: `dim=1(시간 축)으로 붙인다. 반복이 끝나면 길이가 max_new_tokens만큼 늘어난다. 이후 [[bpe-decode]]로 글자로 되돌려 읽는다.`,
});
c('temp-topk', 'temperature · top-k', 'train.generate (제공) · 선택 심화', {
  s: 'logits를 temperature로 나눠 분포를 납작/뾰족하게 만들고, 상위 k개로 후보를 제한한 뒤 확률대로 뽑는다.',
  f: 'train.py:123',
  d: `- temperature < 1: 분포가 뾰족해져 안전한 선택. > 1: 납작해져 다양하지만 엉뚱해진다. 0이면 greedy.
- top-k: 상위 k개 밖의 logits를 -inf로 만들어 이상한 token이 뽑히지 않게 한다.

선택 심화로 token 분포가 어떻게 바뀌는지 비교해 볼 수 있다(교재 5.3).`,
  code: String.raw`        if top_k is not None:
            top_logits, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            min_val = top_logits[:, -1:]
            logits = torch.where(logits < min_val, torch.tensor(float("-inf")).to(logits.device), logits)

        if temperature > 0.0:
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)`,
});

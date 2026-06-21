import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import math
from collections import Counter
from nltk.translate.bleu_score import sentence_bleu

# =========================
# LOAD DATA
# =========================

df = pd.read_csv("./archive/en-fr.csv")
df = df.dropna()

print(df.columns)
print(df.head())

pairs = list(zip(
    df.iloc[:, 0].astype(str).str.lower(),
    df.iloc[:, 1].astype(str).str.lower()
))[:5000]

# =========================
# VOCAB
# =========================

def tokenize(text):
    return text.split()

tokens = []
for s, t in pairs:
    tokens += tokenize(s) + tokenize(t)

counter = Counter(tokens)

word2idx = {
    "<PAD>": 0,
    "<SOS>": 1,
    "<EOS>": 2,
    "<UNK>": 3
}

for w in counter:
    word2idx[w] = len(word2idx)

idx2word = {v: k for k, v in word2idx.items()}
vocab_size = len(word2idx)

# =========================
# ENCODING
# =========================

def encode(sentence):
    return [1] + [word2idx.get(w, 3) for w in sentence.split()] + [2]

def pad(seq, maxlen=10):
    seq = seq[:maxlen]
    return seq + [0] * (maxlen - len(seq))

src_data = [pad(encode(s)) for s, t in pairs]
trg_data = [pad(encode(t)) for s, t in pairs]

X = torch.tensor(src_data[:1000])
Y = torch.tensor(trg_data[:1000])

# =========================
# MODELS (RNN / LSTM / GRU)
# =========================

class RNNModel(nn.Module):
    def __init__(self, vocab, emb, hid):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.rnn = nn.RNN(emb, hid, batch_first=True)
        self.fc = nn.Linear(hid, vocab)

    def forward(self, x):
        x = self.emb(x)
        out, _ = self.rnn(x)
        return self.fc(out)


class LSTMModel(nn.Module):
    def __init__(self, vocab, emb, hid):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.lstm = nn.LSTM(emb, hid, batch_first=True)
        self.fc = nn.Linear(hid, vocab)

    def forward(self, x):
        x = self.emb(x)
        out, _ = self.lstm(x)
        return self.fc(out)


class GRUModel(nn.Module):
    def __init__(self, vocab, emb, hid):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.gru = nn.GRU(emb, hid, batch_first=True)
        self.fc = nn.Linear(hid, vocab)

    def forward(self, x):
        x = self.emb(x)
        out, _ = self.gru(x)
        return self.fc(out)

# =========================
# TRAIN FUNCTION
# =========================

def train(model):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(5):
        optimizer.zero_grad()

        out = model(X)

        loss = criterion(
            out.view(-1, vocab_size),
            Y.view(-1)
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        print(f"Epoch {epoch} | Loss {loss.item():.4f}")

# =========================
# TRAIN MODELS
# =========================

print("\n--- RNN ---")
rnn = RNNModel(vocab_size, 128, 256)
train(rnn)

print("\n--- LSTM ---")
lstm = LSTMModel(vocab_size, 128, 256)
train(lstm)

print("\n--- GRU ---")
gru = GRUModel(vocab_size, 128, 256)
train(gru)

# =========================
# SEQ2SEQ
# =========================

class Encoder(nn.Module):
    def __init__(self, vocab, emb, hid):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.lstm = nn.LSTM(emb, hid, batch_first=True)

    def forward(self, x):
        x = self.emb(x)
        _, (h, c) = self.lstm(x)
        return h, c


class Decoder(nn.Module):
    def __init__(self, vocab, emb, hid):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.lstm = nn.LSTM(emb, hid, batch_first=True)
        self.fc = nn.Linear(hid, vocab)

    def forward(self, x, h, c):
        x = self.emb(x).unsqueeze(1)
        out, (h, c) = self.lstm(x, (h, c))
        return self.fc(out.squeeze(1)), h, c


encoder = Encoder(vocab_size, 128, 256)
decoder = Decoder(vocab_size, 128, 256)

# =========================
# TRAIN SEQ2SEQ
# =========================

def train_seq2seq(encoder, decoder):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(list(encoder.parameters()) + list(decoder.parameters()))

    for epoch in range(5):
        total_loss = 0

        for i in range(200):
            s = X[i].unsqueeze(0)
            t = Y[i].unsqueeze(0)

            h, c = encoder(s)

            input_token = torch.tensor([1])  # SOS
            loss = 0

            for j in range(1, t.shape[1]):
                output, h, c = decoder(input_token, h, c)

                loss += criterion(output, t[:, j])

                input_token = t[:, j]  # teacher forcing

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)

            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch} | Loss {total_loss/200:.4f}")

train_seq2seq(encoder, decoder)

# =========================
# GENERATION
# =========================

def decode(encoder, decoder, src, max_len=10):
    encoder.eval()
    decoder.eval()

    h, c = encoder(src)

    input_token = torch.tensor([1])
    outputs = []

    for _ in range(max_len):
        output, h, c = decoder(input_token, h, c)

        pred = output.argmax(1)
        token = pred.item()

        if token == 2:  # EOS
            break

        outputs.append(token)
        input_token = pred

    return outputs

# =========================
# CLEAN
# =========================

def clean(tokens):
    return [t for t in tokens if t not in [0, 1, 2]]

# =========================
# BLEU
# =========================

sample = pairs[0]

src_sentence = sample[0]
ref_sentence = sample[1].split()

src_tensor = torch.tensor([encode(src_sentence)])

pred_ids = decode(encoder, decoder, src_tensor)
pred_words = [idx2word.get(i, "<UNK>") for i in pred_ids]

print("BLEU Seq2Seq:", sentence_bleu([ref_sentence], clean(pred_words)))

# =========================
# RNN PREDICTION
# =========================

def predict_rnn(model, sentence):
    model.eval()
    x = torch.tensor([encode(sentence)])

    with torch.no_grad():
        out = model(x)

    return out[0].argmax(dim=1).tolist()

pred_ids = predict_rnn(rnn, src_sentence)
pred_words = [idx2word.get(i, "<UNK>") for i in pred_ids]

print("BLEU RNN:", sentence_bleu([ref_sentence], clean(pred_words)))
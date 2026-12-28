/**
 * @brief Compares each step of a small model with PyTorch: batch norm and cross entropy, made of simple operations
 */
#include <string>
#include <unordered_map>
#include <vector>

#include "data/shapes.hpp"
#include "fixtures.hpp"

int main(int, char **argv) {
    const Fixtures fixtures("data", shapes);
    const auto Xtr = fixtures.load<size_t>("Xtr");
    const auto Ytr = fixtures.load<size_t>("Ytr");
    const auto C = fixtures.load<float>("C");
    const auto W1 = fixtures.load<float>("W1");
    const auto b1 = fixtures.load<float>("b1");
    const auto W2 = fixtures.load<float>("W2");
    const auto b2 = fixtures.load<float>("b2");
    const auto bngain = fixtures.load<float>("bngain");
    const auto bnbias = fixtures.load<float>("bnbias");
    const auto batch_size = Xtr.extents(0);

    auto emb = C[Xtr].view({batch_size, W1.extents(0)});
    emb.retain_grad();
    const auto emb_w1 = matmul(emb, W1);
    const auto hprebn = emb_w1 + b1;

    const auto bnmeani = hprebn.mean(0, KeepDim::True);
    const auto bndiff = hprebn - bnmeani;
    const auto bndiff2 = bndiff.pow(2);
    const auto bndiff2_div_n = bndiff2 * (1.0f / static_cast<float>(batch_size));
    const auto bnvar = bndiff2_div_n.sum(0, KeepDim::True);
    const auto bnvar_inv = (bnvar + 1e-5f).pow(-0.5);
    const auto bnraw = bndiff * bnvar_inv;
    const auto hpreact = bngain * bnraw + bnbias;
    const auto h = hpreact.tanh();
    const auto h_w2 = matmul(h, W2);
    const auto logits = h_w2 + b2;

    const auto logit_maxes = logits.max(1, KeepDim::True).values;
    const auto norm_logits = logits - logit_maxes;
    const auto counts = norm_logits.exp();
    const auto counts_sum = counts.sum(1, KeepDim::True);
    const auto counts_sum_inv = counts_sum.pow(-1);
    const auto probs = counts * counts_sum_inv;
    const auto logprobs = probs.log();
    const auto loss = -logprobs.gather(1, Ytr).mean();

    fixtures.check({
        {C, "C"},
        {W1, "W1"},
        {b1, "b1"},
        {W2, "W2"},
        {b2, "b2"},
        {bngain, "bngain"},
        {bnbias, "bnbias"},
        {emb, "emb_view"},
        {emb_w1, "emb_w1"},
        {hprebn, "hprebn"},
        {bnmeani, "bnmeani"},
        {bndiff, "bndiff"},
        {bndiff2, "bndiff2"},
        {bndiff2_div_n, "bndiff2_div_n"},
        {bnvar, "bnvar"},
        {bnvar_inv, "bnvar_inv"},
        {bnraw, "bnraw"},
        {hpreact, "hpreact"},
        {h, "h"},
        {h_w2, "h_w2"},
        {logits, "logits"},
        {logit_maxes, "logit_maxes"},
        {norm_logits, "norm_logits"},
        {counts, "counts"},
        {counts_sum, "counts_sum"},
        {counts_sum_inv, "counts_sum_inv"},
        {probs, "probs"},
        {logprobs, "logprobs"},
        {loss, "loss"},
    });
    return report_results(argv[0]);
}

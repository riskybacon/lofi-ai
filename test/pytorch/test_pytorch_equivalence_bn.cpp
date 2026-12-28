/**
 * @brief Compares a small model with PyTorch, with the layer BatchNorm and with cross_entropy()
 */
#include <string>
#include <unordered_map>
#include <vector>

#include "data_bn/shapes.hpp"
#include "fixtures.hpp"

#include <lofi/nn.hpp>

int main(int, char **argv) {
    const Fixtures fixtures("data_bn", shapes);
    const auto Xtr = fixtures.load<size_t>("Xtr");
    const auto Ytr = fixtures.load<size_t>("Ytr");
    const auto C = fixtures.load<float>("C");
    const auto W1 = fixtures.load<float>("W1");
    const auto W2 = fixtures.load<float>("W2");
    const auto b2 = fixtures.load<float>("b2");
    BatchNorm<float> bn(W1.extents(1), 0.001);

    auto emb = C[Xtr].view({Xtr.extents(0), W1.extents(0)});
    emb.retain_grad();
    const auto hprebn = matmul(emb, W1);
    const auto hpreact = bn(hprebn);
    const auto h = hpreact.tanh();
    const auto h_w2 = matmul(h, W2);
    const auto logits = h_w2 + b2;
    const auto loss = cross_entropy(logits, Ytr.view({Ytr.size()}));

    fixtures.check({
        {C, "C"},
        {W1, "W1"},
        {W2, "W2"},
        {b2, "b2"},
        {emb, "emb_view"},
        {hprebn, "hprebn"},
        {hpreact, "hpreact"},
        {h, "h"},
        {h_w2, "h_w2"},
        {logits, "logits"},
        {loss, "loss"},
    });

    is_close(bn.running_mean, fixtures.load<float>("running_mean"));
    is_close(bn.running_variance, fixtures.load<float>("running_var"));
    bn.eval();
    is_close(bn(hprebn), fixtures.load<float>("hpreact_after_training"));
    return report_results(argv[0]);
}

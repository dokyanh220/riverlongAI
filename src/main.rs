use burn::prelude::*;
use burn::tensor::Device;
use std::time::Instant;

fn main() {
    #[cfg(feature = "cuda")]
    let (name, device) = ("CUDA:0", Device::cuda(0).autodiff());
    #[cfg(not(feature = "cuda"))]
    let (name, device) = ("CPU (burn-flex)", Device::flex().autodiff());

    let n = 1024;
    let x = Tensor::<2>::ones([n, n], &device);
    let w = (Tensor::<2>::ones([n, n], &device) * 0.001).require_grad();

    // 10 bước warmup để CubeCL JIT compile & cache kernel trên GPU
    for _ in 0..10 {
        let loss = x.clone().matmul(w.clone()).powf_scalar(2.0).mean();
        let _grads = loss.backward();
        let _ = loss.into_scalar(); // ép đồng bộ GPU -> CPU
    }

    let steps = 40;
    let t0 = Instant::now();
    let mut last_loss = 0.0f32;
    let mut grad_sample = 0.0f32;

    for _ in 0..steps {
        let loss = x.clone().matmul(w.clone()).powf_scalar(2.0).mean();
        let grads = loss.backward();
        last_loss = loss.into_scalar().elem::<f32>();
        let gw = w.grad(&grads).expect("w phải có gradient");
        grad_sample = gw.slice([0..1, 0..1]).into_scalar().elem::<f32>();
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let ms_per_step = (elapsed * 1000.0) / steps as f64;
    // Forward matmul = 2*N^3 FLOPs; Backward = 2x Forward => ~6*N^3 FLOPs/step
    let gflops = (6.0 * (n as f64).powi(3) * steps as f64) / (elapsed * 1e9);

    assert!(
        last_loss.is_finite() && grad_sample.is_finite(),
        "Phát hiện NaN/Inf!"
    );
    println!(
        "[{name}] steps={steps} | {ms_per_step:.2} ms/step | ~{gflops:.1} GFLOPS | loss={last_loss:.6} | grad[0,0]={grad_sample:.6}"
    );
}

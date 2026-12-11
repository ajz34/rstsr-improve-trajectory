You are going to inspect the gemm routes (and possibly related functionalities) for rstsr-cuda, and you are suggested to discuss with me on how to improve that.

Also see 2026-12-11-gemm-computetype-route/DISCUSS-INIT.md.

I feel that we need to make another time clarify of gemm route. This is also related to last PR remainning job.

Some points on features and things to be considered are:
- Current version of cuda supports emulated F64 or other types, and they are significantly faster on many non-scientific GPUs. Should introduce a way to use that.
- Emulation precison can be setted (like usual F64 seems to be about 53, but we should can allow user to set it to other values). We know that's different to IEEE standard, but we do not really care about that: let the user decide.
- Some other functionalities other than gemm may also be affected by this, like other blas or cusolver functions.
- Some cuda versions may have different API exposed (like cuda 12 differs to cuda 13).
- The scheme is better not too difficult, so that user can easily adapt to it. This also involves how we explain the scheme to user, so also some documentation work and calibration work may be needed.

Also, some discussion points:
- You are not going to assume previous decision on rstsr-cuda all good; you can judge yourself and propose changes if you think better.
- We have not published rstsr-cuda yet; any improvement is possible and not considered breaking. Do what correct and better.
- You can spawn subagents, but limited on that: you are going to think resuolution by this session, only leave mechanical tasks out to subagents. It is suggested to use Deepseek-v4.1-Flash on provider Deepseek.
- Do not assume we will use the same GPU card or architecture. So when designing the decision, you should consider the possibility of different GPU architectures and their capabilities, not overfit to this GPU.

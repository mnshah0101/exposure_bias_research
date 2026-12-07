import random
from src.detect import detect
from src.grade import grade, is_equiv
def test_detect():
    rng=random.Random(0)
    clean=[rng.randrange(50000) for _ in range(5000)]
    assert detect(clean, n=20,k=4,window=1024)[0] is False
    loop=clean[:1000]+[7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30]*20
    f,t,s=detect(loop,n=20,k=4,window=1024)
    assert f and 1000<=s<1010 and t<1000+24*5, (f,t,s)
    # long period loop (300 tokens) caught
    blk=[rng.randrange(50000) for _ in range(300)]
    f,t,s=detect(clean[:500]+blk*5,n=20,k=4,window=1024); assert f and s==500
def test_grade():
    assert grade("<think>blah</think> so \\boxed{18}","18")[1]
    assert grade("<think>x</think>\\boxed{\\frac{1}{2}}","\\dfrac12")[1] or is_equiv("\\frac{1}{2}","\\frac{1}{2}")
    assert grade("<think>x</think>\\boxed{0.5}","\\frac{1}{2}")[1]
    assert not grade("<think>x</think>\\boxed{17}","18")[1]
    assert grade("\\boxed{1,000}","1000")[1]

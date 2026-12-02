from typing import List
from bisect import bisect_left, bisect_right
from heapq import heappush, heappop, heapreplace
from itertools import permutations, accumulate
from math import inf, comb, sqrt, ceil, floor, log, log2, log10
from functools import cache, reduce
from math import gcd, isqrt
from operator import and_, or_, xor, add, mul
from collections import defaultdict, deque, Counter

# from sortedcontainers import SortedList
# from itertools import pairwise

fmin = lambda x, y: x if x < y else y
fmax = lambda x, y: x if x > y else y
from math import lcm
# leetcode 2144(https://leetcode.cn/problems/minimum-cost-of-buying-candies-with-discount/)
# 从大到小贪心+容斥原理
class Solution:
    def minimumCost(self, cost: List[int]) -> int:
        cost.sort(reverse=True)
        # 容斥原理
        return sum(cost)-sum(cost[2::3])

# leetcode 1201(https://leetcode.cn/problems/ugly-number-iii/)
#容斥原理+二分答案法
class Solution:
    def nthUglyNumber(self, n: int, a: int, b: int, c: int) -> int:
        ab,ac,bc,abc=lcm(a,b),lcm(a,c),lcm(b,c),lcm(a,b,c)
        def f(x):
            return x//a+x//b+x//c-x//ab-x//ac-x//bc+x//abc>=n
        mx=min(min(a,b,c)*n,2*10**9)
        return bisect_left(range(mx),True,lo=min(a,b,c),key=f)

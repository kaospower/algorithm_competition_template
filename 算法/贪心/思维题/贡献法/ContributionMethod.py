from typing import List, Optional
from bisect import bisect_left, bisect_right
from heapq import heappush, heappop, heapreplace
from itertools import permutations, accumulate
from math import inf, comb, sqrt, ceil, floor, log, log2, log10
from functools import cache
from math import gcd, isqrt
from collections import defaultdict, deque, Counter

# from sortedcontainers import SortedList
# from itertools import pairwise

fmax = lambda x, y: x if x > y else y
fmin = lambda x, y: x if x < y else y


# leetcode 2262(https://leetcode.cn/problems/total-appeal-of-a-string/description/)
#贡献法
#考虑每个位置字符的贡献
#对于位置i的字符ch,其右侧可从i~n-1延展,总共n-i种
#其左侧可从j~i延展,j为ch上次出现的位置,总共i-j种
#根据乘法原理,每个位置的字符贡献量为(i-j)*(n-i)
#用哈希表记录ch上一次出现的位置,然后叠加贡献量即可
class Solution:
    def appealSum(self, s: str) -> int:
        last = {}
        n = len(s)
        ans = 0
        for i, ch in enumerate(s):
            ans += (i - last.get(ch, -1)) * (n - i)
            last[ch] = i
        return ans
import numpy as np
import math


class DATA:
    """
    Reads the 5-line-per-student format produced by conversion_v2.py:
        <count>
        <question indices>
        <binary answers>
        <topic indices>
        <difficulty buckets>
    Returns zero-padded arrays of shape (n_students, seqlen).
    """
    def __init__(self, n_question, seqlen, separate_char=','):
        self.n_question    = n_question
        self.seqlen        = seqlen
        self.separate_char = separate_char

    def _parse_int_line(self, line):
        tokens = line.split(self.separate_char)
        while tokens and tokens[-1] == '':
            tokens.pop()
        return [int(t) for t in tokens]

    def load_data(self, path):
        """
        Returns
        -------
        q_arr    : (N, seqlen) int64  — question indices, 0=pad
        qa_arr   : (N, seqlen) int64  — qa indices,       0=pad
        t_arr    : (N, seqlen) int64  — topic indices,    0=pad
        d_arr    : (N, seqlen) int64  — difficulty,       0=pad
        """
        q_data, qa_data, t_data, d_data = [], [], [], []

        with open(path, 'r') as f:
            lines = [l.strip() for l in f if l.strip()]

        i = 0
        while i + 4 < len(lines):
            i += 1   # skip count line
            Q = self._parse_int_line(lines[i]); i += 1
            A = self._parse_int_line(lines[i]); i += 1
            T = self._parse_int_line(lines[i]); i += 1
            D = self._parse_int_line(lines[i]); i += 1

            n_split = math.ceil(len(Q) / self.seqlen)
            for k in range(n_split):
                start = k * self.seqlen
                end   = min((k + 1) * self.seqlen, len(Q))
                qs, qas, ts, ds = [], [], [], []
                for idx in range(start, end):
                    q_idx = Q[idx]
                    if q_idx > 0:
                        qs.append(q_idx)
                        qas.append(q_idx + A[idx] * self.n_question)
                        ts.append(T[idx])
                        ds.append(D[idx])
                if qs:
                    q_data.append(qs);  qa_data.append(qas)
                    t_data.append(ts);  d_data.append(ds)

        N = len(q_data)
        q_arr = np.zeros((N, self.seqlen), dtype=np.int64)
        qa_arr= np.zeros((N, self.seqlen), dtype=np.int64)
        t_arr = np.zeros((N, self.seqlen), dtype=np.int64)
        d_arr = np.zeros((N, self.seqlen), dtype=np.int64)

        for j in range(N):
            L = len(q_data[j])
            q_arr[j,  :L] = q_data[j]
            qa_arr[j, :L] = qa_data[j]
            t_arr[j,  :L] = t_data[j]
            d_arr[j,  :L] = d_data[j]

        return q_arr, qa_arr, t_arr, d_arr

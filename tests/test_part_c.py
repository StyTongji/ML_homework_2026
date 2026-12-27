"""C 部分增强模块单元测试：选项解析、扩展白名单算子、全中文提示、不泄答案与诊断。"""
import math
import unittest

from experiments.part_c.solver import (
    DoctorC,
    LABEL_C,
    OPS_C,
    SYMBOL,
    SolverC,
    execute_c,
    explain_c,
    parse_options,
    prepare_c,
)


class TestsPartC(unittest.TestCase):
    def test_parse_list_options_and_units(self):
        s = "['a ) 2400 m ^ 2', 'b ) 1500 m ^ 2', 'c ) 2520 m ^ 2', 'd ) 1200 m ^ 2', 'e ) 2580 m ^ 2']"
        self.assertEqual(parse_options(s), dict(a=2400.0, b=1500.0, c=2520.0, d=1200.0, e=2580.0))
        s2 = 'a ) 154 cm 2 , b ) 308 m 2 , c ) 254 m 2 , d ) 260 m 2 , e ) none of these'
        self.assertEqual(parse_options(s2), dict(a=154.0, b=308.0, c=254.0, d=260.0))

    def test_parse_ratio_and_zero_denominator(self):
        # 对应报告与 PPT 案例 #4
        s = 'a ) 1 : 0 , b ) 1 : 8 , c ) 1 : 7 , d ) 1 : 2 , e ) 1 : 729'
        parsed = parse_options(s)
        self.assertNotIn('a', parsed)
        self.assertAlmostEqual(parsed['e'], 1.0 / 729.0, places=9)
        # 不应把带 am/pm 的时间误判为比例
        t = 'a ) 3 : 30 pm , b ) 4 : 00 pm , c ) 4 : 30 pm , d ) 5 : 00 pm , e ) 5 : 30 pm'
        self.assertEqual(parse_options(t), {})

    def test_parse_mixed_fraction_and_duplicate_labels(self):
        s = 'a ) 5 , b ) 5 1 / 2 , c ) 7 1 / 2 , d ) 6 , e ) 9 1 / 2'
        self.assertEqual(parse_options(s), dict(a=5.0, b=5.5, c=7.5, d=6.0, e=9.5))
        dup = 'a ) a ) 2 , b ) b ) 5 , c ) c ) 7 , d ) d ) 5 , e ) e ) 8'
        self.assertEqual(parse_options(dup), dict(a=2.0, b=5.0, c=7.0, d=5.0, e=8.0))

    def test_all_ops_have_chinese_labels(self):
        missing = [op for op in OPS_C if op not in SYMBOL and op not in LABEL_C]
        self.assertEqual(missing, [])

    def test_extended_whitelist_ops_and_safety(self):
        with self.assertRaises(KeyError):
            execute_c('untrusted_op(n0)', [4.0])
        val, steps = execute_c('surface_cube(n0)', [4.0])
        self.assertEqual(val, 96.0)
        self.assertEqual(steps, ['求立方体表面积(4)'])
        self.assertAlmostEqual(execute_c('quadrilateral_area(n2,n1,n0)', [12.0, 16.0, 14.0])[0], 196.0)
        self.assertAlmostEqual(execute_c('volume_cone(n0,n1)', [10.0, 21.0])[0], math.pi * 700.0)
        self.assertAlmostEqual(execute_c('cube_edge_by_volume(n0)', [4096.0])[0], 16.0)
        self.assertEqual(execute_c('permutation(n0,n1)', [5.0, 2.0])[0], 20.0)
        self.assertAlmostEqual(execute_c('triangle_area_three_edges(n0,n1,n2)', [3.0, 4.0, 5.0])[0], 6.0)

    def test_solver_ratio_case4_and_no_answer_leak(self):
        # 复现并修复测试集 #4（1:9 的立方比）
        q = 'the triplicate ratio of 1 : 9 is ?'
        opts = 'a ) 1 : 0 , b ) 1 : 8 , c ) 1 : 7 , d ) 1 : 2 , e ) 1 : 729'
        formula = 'power(n0,const_3)|power(n1,const_3)|divide(#0,#1)|'
        item = prepare_c(q, opts, '', [(0.95, formula, 0)], [])
        self.assertEqual(item['answers'][0]['pred'], 'e')
        text = explain_c(item, [0, 2])
        self.assertNotIn('答案', text)
        self.assertNotIn('1 : 729', text)
        self.assertNotIn('选项', text)
        # 百分比例题：确认不泄露最终选项或结果 25 %
        pct_item = prepare_c(
            '45 is what percent of 180 ?',
            'a ) 15 % , b ) 20 % , c ) 25 % , d ) 30 % , e ) 40 %',
            '45 / 180 = 0.4',
            [(0.9, 'divide(n0,n1)|multiply(#0,const_100)|', 0)],
            [],
        )
        pct_text = explain_c(pct_item, [0, 2, 3])
        self.assertNotIn('答案', pct_text)
        self.assertNotIn('25 %', pct_text)

    def test_doctor_extended_inputs(self):
        self.assertIn('成立', DoctorC.check('1,000 + 200 = 1,200'))
        self.assertIn('成立', DoctorC.check('25% * 80 = 20'))
        self.assertIn('乘法有误', DoctorC.check('25% * 80 = 25'))
        self.assertIn('成立', DoctorC.check('1/2 + 1/4 = 0.75'))
        self.assertIn('成立', DoctorC.check('1/2 + 1/4 = 3/4'))
        self.assertIn('加法有误', DoctorC.check('1/2 + 1/4 = 1/3'))
        self.assertIn('除法有误', DoctorC.check('45 / 180 = 0.4'))
        self.assertIn('除数为零', DoctorC.check('3/0=0'))
        self.assertIn('除数为零', DoctorC.check('1/0 + 2 = 3'))
        self.assertIn('写成', DoctorC.check('abc'))


if __name__ == '__main__':
    unittest.main()

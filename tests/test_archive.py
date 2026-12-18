# 使用真实内置 TXT 做离线回归。执行 python -m unittest tests.test_archive -v。
import unittest
from fastapi.testclient import TestClient
from backend.archive import records, search_archive
from backend.main import app
from evaluation.benchmark import questions

class ArchiveTests(unittest.TestCase):
    # 核对资料编号、段落和题库覆盖，确保每篇资料都有五类问题。
    def test_unique_sources(self):
        self.assertEqual(len({d.key for d in records()}),40)
        self.assertTrue(all(d.source.startswith("https://") and d.paragraphs for d in records()))

    def test_coverage(self):
        keys={d.key for d in records()}
        self.assertEqual(set(questions()),{key+t for key in keys for t in 'TPDEF' })

    # 全角缩写和小写缩写应定位同一仪器，零分文档不能用于凑足返回数。
    def test_language_normalization(self):
        self.assertEqual(search_archive('ＳＨＥＲＬＯＣ'),search_archive('sherloc'))
        self.assertEqual(search_archive('SHERLOC')[0]['key'],'S03')

    def test_no_spurious_zero_score(self):
        self.assertEqual(search_archive('zzzqqqzzz'),[])
        self.assertEqual(search_archive('  ！ '),[])

    # 同一关键词换主题应得到不同结果，验证先筛选后排序。
    def test_filtered_results(self):
        self.assertEqual(search_archive('RIMFAX','C'),[])
        self.assertEqual(search_archive('RIMFAX','S')[0]['key'],'S06')
        self.assertLessEqual(len(search_archive('毅力号')),5)

    # 通过 HTTP 入口检查参数边界和原文、出处能否一并返回。
    def test_archive_validation(self):
        with TestClient(app) as c:
            for params in [dict(q=''),dict(q='a'*241),dict(q='x',limit=12),dict(q='x',scope='typo')]:
                self.assertEqual(c.get('/api/archive/search',params=params).status_code,422)

    def test_citable_result(self):
        with TestClient(app) as c:
            r=c.get('/api/archive/search',params={'q':'车轮','limit':1}).json()
            self.assertEqual(len(r),1)
            self.assertEqual(r[0]['key'],'M12')
            self.assertIn('独立转向电机',''.join(r[0]['paragraphs']))
            self.assertIn('nasa.gov/',r[0]['source'])

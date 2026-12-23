# 问答清晰度分类与跨场景迁移
from lab_data import read_qe, prepare_qe, prepare_qnli
from models import experiment
from plots import draw, finish


def main():
    labels = {"Clear Reply": 0, "Ambivalent": 1,
              "Clear Non-Reply": 2}
    train, test = read_qe()
    qe = prepare_qe((train, test), labels)
    qnli = prepare_qnli()

    results, times = experiment(qe, qnli)
    draw(qe, results)
    finish(results, times)


if __name__ == "__main__":
    main()

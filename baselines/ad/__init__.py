from baselines.ad import nsigma, spot, birch, unibcp, bocpd

METHODS = {
    "nsigma": nsigma.detect,
    "spot":   spot.detect,
    "birch":  birch.detect,
    "unibcp": unibcp.detect,
    "bocpd":  bocpd.detect,
}

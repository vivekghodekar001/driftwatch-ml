from driftwatch.core import real_feature_drift

if __name__ == "__main__":
    print("UCI Air Quality: early vs late window drift")
    for feat, rep in real_feature_drift().items():
        print(feat, rep)

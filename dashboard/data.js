window.EXPERIMENT_DATA = {
  "configSignature": "89e0660603b5c308",
  "sampleNumber": 559,
  "topN": 10,
  "methods": [
    {
      "name": "Full-search",
      "ratio": 1.0,
      "capacity": 7.995967293953949,
      "active": 1.421,
      "ber": 0.0040217916666666674,
      "reliableBits": 79959.6729395395,
      "color": "#2563eb"
    },
    {
      "name": "Supervised DNN",
      "ratio": 0.9103492405291888,
      "capacity": 7.478885831861709,
      "active": 1.415,
      "ber": 0.019011370351060132,
      "reliableBits": 74788.85831861709,
      "color": "#07966f"
    },
    {
      "name": "Unsupervised DNN",
      "ratio": 0.8974085774127379,
      "capacity": 7.384429625689983,
      "active": 1.309,
      "ber": 0.00972339659110877,
      "reliableBits": 73844.29627458692,
      "color": "#b7791f"
    },
    {
      "name": "DQN",
      "ratio": 0.9115732772510476,
      "capacity": 7.299635054327577,
      "active": 1.5145,
      "ber": 0.04796621333333333,
      "reliableBits": 72996.35054327577,
      "color": "#d6455d"
    },
    {
      "name": "Branching DQN global",
      "ratio": 0.6251675568021015,
      "capacity": 5.160207590548083,
      "active": null,
      "ber": null,
      "reliableBits": null,
      "color": "#7c5cbf"
    },
    {
      "name": "Branching DQN difference",
      "ratio": 0.7260377778677648,
      "capacity": 6.111642432839034,
      "active": null,
      "ber": null,
      "reliableBits": null,
      "color": "#9a6fd4"
    },
    {
      "name": "Greedy",
      "ratio": 0.7346878708709892,
      "capacity": 6.0052060945560735,
      "active": null,
      "ber": null,
      "reliableBits": null,
      "color": "#8a6d3b"
    },
    {
      "name": "Best-of-100",
      "ratio": 0.7067379637615769,
      "capacity": 5.931387187790647,
      "active": null,
      "ber": null,
      "reliableBits": null,
      "color": "#a08a5c"
    },
    {
      "name": "Random",
      "ratio": 0.30579359614199486,
      "capacity": 2.7313031282335207,
      "active": 4.7945,
      "ber": 0.35737572666666667,
      "reliableBits": 27313.0312823352,
      "color": "#64748b"
    },
    {
      "name": "All-max",
      "ratio": 0.2829539238806162,
      "capacity": 2.637914531017844,
      "active": 6.0,
      "ber": 0.381654825,
      "reliableBits": 26379.145310178435,
      "color": "#94a3b8"
    }
  ],
  "linkLevelMethods": [
    "Full-search",
    "Supervised DNN",
    "Unsupervised DNN",
    "DQN",
    "Random",
    "All-max"
  ],
  "decoding": [
    {
      "name": "Supervised DNN",
      "argmax": 0.909846,
      "topn": 0.998815,
      "argmaxStd": 0.005506,
      "topnStd": 4.8e-05,
      "seeds": 3,
      "singleArgmax": 0.9103492405291888,
      "singleTopn": 0.9988022494347795,
      "gain": 8.896899999999997,
      "color": "#07966f"
    },
    {
      "name": "Unsupervised DNN",
      "argmax": 0.898017,
      "topn": 0.993697,
      "argmaxStd": 0.005111,
      "topnStd": 0.000628,
      "seeds": 3,
      "singleArgmax": 0.8974085774127379,
      "singleTopn": 0.995736809897527,
      "gain": 9.56800000000001,
      "color": "#b7791f"
    },
    {
      "name": "DQN",
      "argmax": 0.880181,
      "topn": 0.917866,
      "argmaxStd": 0.01669,
      "topnStd": 0.01547,
      "seeds": 3,
      "singleArgmax": 0.9115732772510476,
      "singleTopn": 0.9400083778414087,
      "gain": 3.768499999999997,
      "color": "#d6455d"
    },
    {
      "name": "Branching DQN global",
      "argmax": 0.633244,
      "topn": 0.804196,
      "argmaxStd": 0.019303,
      "topnStd": 0.0097,
      "seeds": 3,
      "singleArgmax": 0.6251675568021015,
      "singleTopn": 0.7973541364047066,
      "gain": 17.0952,
      "color": "#7c5cbf"
    },
    {
      "name": "Branching DQN difference",
      "argmax": 0.723949,
      "topn": 0.868629,
      "argmaxStd": 0.001907,
      "topnStd": 0.004382,
      "seeds": 3,
      "singleArgmax": 0.7260377778677648,
      "singleTopn": 0.8677867115791031,
      "gain": 14.468000000000004,
      "color": "#9a6fd4"
    }
  ],
  "gnnSeeds": [
    {
      "k": 4,
      "seeds": 3,
      "argmax": 0.9970856262366704,
      "argmaxStd": 0.00017881419570362162,
      "topn": 0.9999694841085667,
      "topnStd": 4.908619442850853e-06
    },
    {
      "k": 5,
      "seeds": 3,
      "argmax": 0.9967449219287103,
      "argmaxStd": 0.0006277182425199523,
      "topn": 0.9999335795929282,
      "topnStd": 2.1604456797398974e-05
    },
    {
      "k": 6,
      "seeds": 3,
      "argmax": 0.9969369639092923,
      "argmaxStd": 0.0013998574664994504,
      "topn": 0.9998404171853733,
      "topnStd": 2.4917407649901447e-05
    },
    {
      "k": 7,
      "seeds": 3,
      "argmax": 0.9963989902797895,
      "argmaxStd": 0.0005156546863394516,
      "topn": 0.999776034243629,
      "topnStd": 5.172294951492599e-05
    },
    {
      "k": 8,
      "seeds": 3,
      "argmax": 0.9955236900118575,
      "argmaxStd": 0.00020449904944662471,
      "topn": 0.9996592004958175,
      "topnStd": 3.823267940309679e-05
    },
    {
      "k": 9,
      "seeds": 3,
      "argmax": 0.9946950897807691,
      "argmaxStd": 0.0005038424660503264,
      "topn": 0.9995785634290102,
      "topnStd": 7.086087571557535e-05
    },
    {
      "k": 10,
      "seeds": 3,
      "argmax": 0.9950659038389765,
      "argmaxStd": 0.0006431345015795628,
      "topn": 0.9994002443798969,
      "topnStd": 6.372930748276637e-05
    }
  ],
  "scaling": [
    {
      "k": 6,
      "condition": "\ubc18\uacbd 8m",
      "realistic": true,
      "sirDb": 17.368741060737634,
      "argmax": 0.9970542492681506,
      "topn": 0.9999686005627559,
      "localSearch": 1.0,
      "modelMs": 0.0851576333333289,
      "localSearchMs": 3.2685621416665533,
      "fullSearchSeconds": 0.0015265625
    },
    {
      "k": 10,
      "condition": "\ubc18\uacbd 8m",
      "realistic": true,
      "sirDb": 12.147173025759496,
      "argmax": 0.9965405200751695,
      "topn": 0.9995778355451591,
      "localSearch": 0.9999587470026999,
      "modelMs": 0.18184722500000916,
      "localSearchMs": 10.36194487499961,
      "fullSearchSeconds": 0.9541015625
    },
    {
      "k": 15,
      "condition": "\ubc18\uacbd 8m",
      "realistic": true,
      "sirDb": 9.346027393221894,
      "argmax": 0.9914402638861778,
      "topn": 0.996838998194425,
      "localSearch": 0.9998772564078265,
      "modelMs": 0.30690485833334924,
      "localSearchMs": 25.618527066667223,
      "fullSearchSeconds": 2981.5673828125
    },
    {
      "k": 20,
      "condition": "\ubc18\uacbd 8m",
      "realistic": true,
      "sirDb": 7.1035830589907185,
      "argmax": 0.9837554674567305,
      "topn": 0.9942319461919347,
      "localSearch": 0.9999704833188531,
      "modelMs": 0.6193996500000409,
      "localSearchMs": 52.47732012500018,
      "fullSearchSeconds": 9317398.071289062
    },
    {
      "k": 6,
      "condition": "\ubc18\uacbd 15m",
      "realistic": true,
      "sirDb": 9.353115442284937,
      "argmax": 0.9992868864468879,
      "topn": 0.9999089395122758,
      "localSearch": 0.9999999999999998,
      "modelMs": 0.09771493333333345,
      "localSearchMs": 3.2984243666666746,
      "fullSearchSeconds": 0.0015265625
    },
    {
      "k": 10,
      "condition": "\ubc18\uacbd 15m",
      "realistic": true,
      "sirDb": 4.443404537863095,
      "argmax": 0.992650738882729,
      "topn": 0.9994179600008773,
      "localSearch": 0.9999322577236691,
      "modelMs": 0.19130763333333373,
      "localSearchMs": 10.301783658333214,
      "fullSearchSeconds": 0.9541015625
    },
    {
      "k": 15,
      "condition": "\ubc18\uacbd 15m",
      "realistic": true,
      "sirDb": 1.747519132051162,
      "argmax": 0.9886166600368979,
      "topn": 0.997242908363361,
      "localSearch": 0.9997991378269497,
      "modelMs": 0.31779513333332804,
      "localSearchMs": 25.107302800000188,
      "fullSearchSeconds": 2981.5673828125
    },
    {
      "k": 20,
      "condition": "\ubc18\uacbd 15m",
      "realistic": true,
      "sirDb": -0.7587768783269665,
      "argmax": 0.981374138825659,
      "topn": 0.9952977766307264,
      "localSearch": 0.9997896116446399,
      "modelMs": 0.5195010416666553,
      "localSearchMs": 49.28938095000009,
      "fullSearchSeconds": 9317398.071289062
    },
    {
      "k": 6,
      "condition": "\uc81c\uc57d \uc5c6\uc74c",
      "realistic": false,
      "sirDb": -13.175831203449683,
      "argmax": 0.9955233387394897,
      "topn": 0.999996253479304,
      "localSearch": 0.9991064429518123,
      "modelMs": 0.11830000833333483,
      "localSearchMs": 3.3049531583333294,
      "fullSearchSeconds": 0.0015265625
    },
    {
      "k": 10,
      "condition": "\uc81c\uc57d \uc5c6\uc74c",
      "realistic": false,
      "sirDb": -15.991215322844111,
      "argmax": 0.9964404612870006,
      "topn": 1.0,
      "localSearch": 1.0,
      "modelMs": 0.2260100666666672,
      "localSearchMs": 9.84161529166669,
      "fullSearchSeconds": 0.9541015625
    },
    {
      "k": 15,
      "condition": "\uc81c\uc57d \uc5c6\uc74c",
      "realistic": false,
      "sirDb": -20.19419831380042,
      "argmax": 0.9905609993506634,
      "topn": 0.9991280598426419,
      "localSearch": 0.9997341147710856,
      "modelMs": 0.38297013333333796,
      "localSearchMs": 23.14513019999997,
      "fullSearchSeconds": 2981.5673828125
    },
    {
      "k": 20,
      "condition": "\uc81c\uc57d \uc5c6\uc74c",
      "realistic": false,
      "sirDb": -22.393643309476587,
      "argmax": 0.9910873431509153,
      "topn": 0.999672319225342,
      "localSearch": 1.0,
      "modelMs": 0.57157708333333,
      "localSearchMs": 41.671290675000115,
      "fullSearchSeconds": 9317398.071289062
    }
  ],
  "ratioPreview": [
    {
      "sample": 1,
      "full": 1.0,
      "supervised": 1.0,
      "unsupervised": 0.999999958378635,
      "dqn": 0.7647783480392575
    },
    {
      "sample": 2,
      "full": 1.0,
      "supervised": 0.0,
      "unsupervised": 0.0,
      "dqn": 0.8566441898255137
    },
    {
      "sample": 3,
      "full": 1.0,
      "supervised": 1.0,
      "unsupervised": 1.0000000081186766,
      "dqn": 1.0
    },
    {
      "sample": 4,
      "full": 1.0,
      "supervised": 0.9459047054626757,
      "unsupervised": 0.999999965896265,
      "dqn": 0.9237034743037821
    },
    {
      "sample": 5,
      "full": 1.0,
      "supervised": 0.45607858537703955,
      "unsupervised": 0.9846539241149549,
      "dqn": 1.0
    },
    {
      "sample": 6,
      "full": 1.0,
      "supervised": 0.0,
      "unsupervised": 0.0,
      "dqn": 0.624409347305978
    },
    {
      "sample": 7,
      "full": 1.0,
      "supervised": 0.9909861653898132,
      "unsupervised": 0.9999999683410784,
      "dqn": 0.9809317201712994
    },
    {
      "sample": 8,
      "full": 1.0,
      "supervised": 0.8404038288466651,
      "unsupervised": 0.995569677571649,
      "dqn": 0.8291996092895854
    }
  ],
  "samplePowers": [
    {
      "name": "Full-search",
      "ratio": 1.0,
      "color": "#2563eb",
      "powers": [
        1.0,
        1.0,
        0.5,
        0.0,
        0.75,
        0.0
      ]
    },
    {
      "name": "Supervised DNN",
      "ratio": 0.8912664016651652,
      "color": "#07966f",
      "powers": [
        1.0,
        0.25,
        1.0,
        0.0,
        0.25,
        0.0
      ]
    },
    {
      "name": "Unsupervised DNN",
      "ratio": 0.9899290204048157,
      "color": "#b7791f",
      "powers": [
        1.0,
        1.0,
        1.0,
        0.0,
        1.0,
        0.0
      ]
    },
    {
      "name": "DQN",
      "ratio": 0.9410775066962336,
      "color": "#d6455d",
      "powers": [
        0.5,
        0.25,
        0.5,
        0.0,
        0.5,
        0.0
      ]
    }
  ]
};

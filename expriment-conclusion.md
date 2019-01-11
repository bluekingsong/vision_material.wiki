higher input image resolution lead to better location accuracy for small objects ( better PR at high IOU) but lead to all objects hard to find at low IOU(0.3)

low/high resolution compare:

0.3 capital_sum p=0.934 r=0.985 p1=0.907 r1=0.989 dp -2.7 dr 0.4
0.3 date p=0.952 r=0.973 p1=0.912 r1=0.975 dp -4 dr 0.2
0.3 department p=0.735 r=0.766 p1=0.629 r1=0.856 dp -10.6 dr 9
0.3 hospital p=0.844 r=0.916 p1=0.722 r1=0.924 dp -12.2 dr 0.8
0.3 ll_sum p=0.874 r=0.893 p1=0.808 r1=0.933 dp -6.6 dr 4
0.3 name p=0.959 r=0.958 p1=0.951 r1=0.974 dp -0.8 dr 1.6
0.3 no p=0.969 r=0.995 p1=0.962 r1=0.995 dp -0.7 dr 0
0.3 tc_key p=0.752 r=0.697 p1=0.626 r1=0.714 dp -12.6 dr 1.7
0.3 tc_money p=0.751 r=0.686 p1=0.659 r1=0.714 dp -9.2 dr 2.8
0.3 title1 p=0.838 r=0.985 p1=0.833 r1=0.970 dp -0.5 dr -1.5
0.3 title2 p=0.829 r=0.986 p1=0.838 r1=0.971 dp 0.9 dr -1.5
0.3 title p=0.955 r=0.992 p1=0.935 r1=0.991 dp -2 dr -0.1
0.5 capital_sum p=0.924 r=0.975 p1=0.880 r1=0.959 dp -4.4 dr -1.6
0.5 date p=0.900 r=0.923 p1=0.858 r1=0.925 dp -4.2 dr 0.2
0.5 department p=0.624 r=0.650 p1=0.550 r1=0.751 dp -7.4 dr 10.1
0.5 hospital p=0.810 r=0.879 p1=0.655 r1=0.840 dp -15.5 dr -3.9
0.5 ll_sum p=0.832 r=0.850 p1=0.780 r1=0.900 dp -5.2 dr 5
0.5 name p=0.922 r=0.921 p1=0.921 r1=0.944 dp -0.1 dr 2.3
0.5 no p=0.961 r=0.987 p1=0.947 r1=0.980 dp -1.4 dr -0.7
0.5 tc_key p=0.610 r=0.566 p1=0.530 r1=0.604 dp -8 dr 3.8
0.5 tc_money p=0.613 r=0.559 p1=0.572 r1=0.621 dp -4.1 dr 6.2
0.5 title1 p=0.812 r=0.970 p1=0.833 r1=0.970 dp 2.1 dr 0
0.5 title2 p=0.829 r=0.986 p1=0.825 r1=0.957 dp -0.4 dr -2.9
0.5 title p=0.950 r=0.989 p1=0.886 r1=0.939 dp -6.4 dr -5
0.7 capital_sum p=0.729 r=0.769 p1=0.620 r1=0.676 dp -10.9 dr -9.3
0.7 date p=0.430 r=0.441 p1=0.584 r1=0.630 dp 15.4 dr 18.9
0.7 department p=0.270 r=0.282 p1=0.350 r1=0.478 dp 8 dr 19.6
0.7 hospital p=0.527 r=0.571 p1=0.441 r1=0.566 dp -8.6 dr -0.5
0.7 ll_sum p=0.367 r=0.375 p1=0.593 r1=0.684 dp 22.6 dr 30.9
0.7 name p=0.389 r=0.388 p1=0.703 r1=0.721 dp 31.4 dr 33.3
0.7 no p=0.732 r=0.751 p1=0.733 r1=0.758 dp 0.1 dr 0.7
0.7 tc_key p=0.254 r=0.236 p1=0.351 r1=0.400 dp 9.7 dr 16.4
0.7 tc_money p=0.188 r=0.172 p1=0.351 r1=0.381 dp 16.3 dr 20.9
0.7 title1 p=0.688 r=0.821 p1=0.603 r1=0.701 dp -8.5 dr -12
0.7 title2 p=0.646 r=0.768 p1=0.450 r1=0.522 dp -19.6 dr -24.6
0.7 title p=0.862 r=0.897 p1=0.503 r1=0.533 dp -35.9 dr -36.4
gt_text_filename [score_thres] p=pred_text_filename r= p1= r1= dp 0 dr 0
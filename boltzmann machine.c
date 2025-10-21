// ボルツマンマシンの学習。

// 入出力・隠れ素子の指定、結線構造はファイル weight.dat に書き込んでおく。
// 訓練用データはファイル prob.dat に書き込んでおく。
// ファイル内の要素の区切りはスペースコードで与える。

// weight.dat の形式： 
//行列Ａによって結線構造を記述する。
// Nを素子数とする時、行列Ａ、Ｗの行数、列数を N+1とする。
// (N+1とするのは閾値分を表すため。閾値の値は第１行及び第１列に記述する。)
// ファイルには、最初に行列Ａの要素を、第1行から順に行毎に各列の値をスペースで
// 区切って記入する。
// 行列Ａ、Ｗの要素の意味を示す前に、素子を順序付けておく必要がある。まず、
// 素子を入力、出力、隠れ素子毎にグループ分けし、この順にiの小さい方から並べる。x[i]は、
// i=0 を閾値表現用の入力素子、i=1 から i=NUM_INPUT までを通常の入力素子、i=NUM_INPUT+1
// から i=NUM_INPUT+NUM_HIDDEN を隠れ素子、NUM_INPUT+NUM_HIDDEN+1 から 
// NUM_INPUT+NUM_HIDDEN+NUM_OUTPUTまでを出力素子とする。
// 行列Ａ、Ｗは対称行列であるので、i>jとして、素子iと素子jの間に結線がある場合は、
// a[i][j] = 1、ない場合には a[i][j] = 0 とし、対角成分は０とする。また、i<jの部分は
// a[i][j]=a[j][i]の関係式によって定める。ファイルにはi>jの部分だけを記述する。
// Ｗには、i>jとして、素子iと素子jの間の結線の重みを、w[i][j] の値で与える。対角成分は０とし、
// i<j の部分は w[i][j]=w[j][i]の関係式によって定める。

// prob.dat の形式：
// 入力素子数がＮ、出力素子数がＭである時、入力値組数は２のＮ乗、出力値組数は２のＭ乗となる。
// そこで行数を２のＭ乗、列数を２のＮ乗とする行列Ｑを用意して、そのi行j列成分q[i][j]に
// 入力値組がjの2進数表現である時に出力値組がiの２進数表現となる確率を記入する。
// また２のＮ乗をサイズとする配列qinを用いてqin[i]に入力値組がiの2進数表現となる
// 確率を記入する。
// ファイルには、最初にqin[i]の値をi=0から入力素子値組数分記入する。
// それに続けて、q[i][j]の値をi=0から出力素子値組数分まで、
// 各i毎にj=0から入力素子値組数分記入する。

#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#define NUM_LEARN 5000  // 学習の繰り返し回数をここで指定する。
#define NUM_UPDATE 400   // 素子値の状態更新回数をここで指定する。
#define NUM_INPUT 3	    // 入力素子数。
#define NUM_HIDDEN 5	// 隠れ素子数。
#define NUM_OUTPUT 1	// 出力素子数。
#define NUM_INPUT_PATTERN 8 // 入力値組数。２のNUM_INPUT乗をここに記入する。
#define NUM_OUTPUT_PATTERN 2 // 出力値組数。２のNUM_OUTPUT乗をここに記入する。
#define EPSILON 0.2	 // 学習時の重み修正の程度を決める。

// 入力素子値組出現確率を格納する配列。
float qin[NUM_INPUT_PATTERN];	
// 学習目標の出力素子値組出現確率を格納する配列。
float q[NUM_OUTPUT_PATTERN][NUM_INPUT_PATTERN];	
// 実際の出力素子値組出現確率を格納する配列。
float p[NUM_OUTPUT_PATTERN][NUM_INPUT_PATTERN];	
// 本文中では入力素子をｘ、隠れ素子をｈ、出力素子をｙで表したが、プログラムでは
// これらを全て配列x[i]で表しているので注意すること。なお閾値表現用の素子は
// 本書中ではＣで表しているが、プログラム中では x[0] で表している。
int x[NUM_INPUT+NUM_HIDDEN+NUM_OUTPUT+1]; // 閾値表現用に１つ余分に確保。
int a[NUM_INPUT+NUM_HIDDEN+NUM_OUTPUT+1][NUM_INPUT+NUM_HIDDEN+NUM_OUTPUT+1]; // 閾値表現用に１つ余分に確保。
float w[NUM_INPUT+NUM_HIDDEN+NUM_OUTPUT+1][NUM_INPUT+NUM_HIDDEN+NUM_OUTPUT+1]; // 閾値表現用に１つ余分に確保。
int wp[NUM_INPUT+NUM_HIDDEN+NUM_OUTPUT+1][NUM_INPUT+NUM_HIDDEN+NUM_OUTPUT+1]; // 学習時に結線の両側の素子が同時に１になる頻度。
int wn[NUM_INPUT+NUM_HIDDEN+NUM_OUTPUT+1][NUM_INPUT+NUM_HIDDEN+NUM_OUTPUT+1]; // 学習時に結線の両側の素子が同時に１になる頻度。
int sigmoid_table[100]; // 計算高速化のためのシグモイド関数値のテーブル。

void main()
{
    int total_num_of_units, ilearn, iupdate, input_pattern, output_pattern, i, j;
    float net_input, error, error_for_each_input, epsilon;
    int inet_input, random_number, left_boundary, right_boundary, tmp;
    FILE *stream;

    total_num_of_units = NUM_INPUT+NUM_HIDDEN+NUM_OUTPUT;// 閾値表現用の素子はここでは除く。
    epsilon = (float)EPSILON;

    // 計算高速化のためシグモイド関数のテーブルの作成。ゲインは1に固定。
    for ( i = 0; i < 100; i++ ) 
    {
        sigmoid_table[i] = (int)( RAND_MAX * (1.0 / (1.0 + exp( (double)(i-50) * -0.2 ) ) ) );
    }

    // 結線構造のファイルからの読み込み。
    stream = fopen( "weight.dat", "r" );
    if( stream == NULL )
    {
        printf( "ファイルweight.datをオープンできません。\n" );
        exit(0);
    }
    else
    {
        /* ファイルからまず行列Ａ用のデータを読みこむ */
        for ( i = 0; i < total_num_of_units +1; i++ )
        {
            a[i][i] = 0;
            for ( j = 0; j < i; j++ ) 
	        {
                fscanf( stream, "%d", &a[i][j] );
	            a[j][i] = a[i][j];
	        }
	    }

        /* 読み込んだデータの表示 */
        printf( "結線の存在を示す行列Ａ:\n");
        for ( i = 0; i < total_num_of_units +1; i++ )
	    {
            printf( "第 %d 行:   ", i );
            for ( j = 0; j < total_num_of_units+1; j++ ) 
	        {
                printf( " %d ", a[i][j] );
	        }
            printf( "\n" );
	    }
        fclose( stream );
   }

   // 入力値組の出現確率、及び学習目標の確率行列Ｑのファイルからの読み込み。
   stream = fopen( "prob.dat", "r" );
   if( stream == NULL )
   {
       printf( "ファイルprob.datをオープンできません。\n" );
       exit(0);
   }
   else
   {
       /* ファイルからデータを読みこむ */
       for ( j = 0; j < NUM_INPUT_PATTERN; j++ ) 
	   {
           fscanf( stream, "%f", &qin[j] );
       }
       for ( i = 0; i < NUM_OUTPUT_PATTERN; i++ )
	   {
           for ( j = 0; j < NUM_INPUT_PATTERN; j++ ) 
	       {
               fscanf( stream, "%f", &q[i][j] );
	       }
	   }

       /* 読み込んだデータの表示 */
       printf( "各入力値組の出現確率):\n");
       for ( j = 0; j < NUM_INPUT_PATTERN; j++ ) 
	   {
           printf(" %f ", qin[j] );
       }
       printf( "\n" );
       printf( "学習目標の確率行列Ｑ(各入力値組に対する出力値組の出現確率):\n");
       printf( "行列Ｑでは列が入力値組、行が出力値組を表す(q[output_pattern][input_pattern])。\n");
       for ( i = 0; i < NUM_OUTPUT_PATTERN; i++ )
	   {
           for ( j = 0; j < NUM_INPUT_PATTERN; j++ ) 
	       {
               printf(" %f ", q[i][j] );
	       }
           printf( "\n" );
       }
       fclose( stream );
   }

   // ボルツマンマシンの学習。
   // 乱数の種の設定。
   srand(0);
   // 重みの初期化。
   for ( i = 0; i < total_num_of_units +1; i++ )
   {
       for ( j = 0; j < total_num_of_units+1; j++ ) 
       {
           w[i][j] = 0;
       }
   }

   // 学習の繰り返しループ。
   for ( ilearn = 0; ilearn < NUM_LEARN; ilearn++ )
   {

       // 入力素子値組をqinの確率に従って発生する。
       random_number = rand();
       right_boundary = 0;
       for ( input_pattern = 0; input_pattern < NUM_INPUT_PATTERN; input_pattern++ )
	   {
	       left_boundary = right_boundary;
           right_boundary = left_boundary + (int)(qin[input_pattern] * RAND_MAX);
	       if ( (random_number < right_boundary) && (random_number > left_boundary) )
	           break;
	   }
       // input_pattern の２進数表現が入力値組となる。
       // この入力値組をボルツマンマシンへの入力として設定する。
       tmp = input_pattern;
       for ( i = 1; i < NUM_INPUT+1; i++ )
	   {
           x[i] = tmp % 2;
	       tmp = tmp / 2;
	   }
       // 閾値用に x[0] = 1.0 とする。
       x[0] = 1;

       // 配列の初期化。
       for ( i = 0; i < total_num_of_units +1; i++ )
	   {
           for ( j = 0; j < i; j++ ) 
	       {
	           wp[i][j] = 0;
               wn[i][j] = 0;
	       }
       }
       for ( i = 0; i < NUM_OUTPUT_PATTERN; i++ )
	   {
           p[i][input_pattern] = 0;
	   }

       // まずは入出力素子値を固定し、隠れ素子のみを状態更新し、結線両端の素子値が同時に１
       // となる頻度を求める。状態更新回数は素子当たり NUM_UPDATE とする。素子iと素子jが
       // 同時に１となる頻度はi>jとして、wp[i][j] に記録する。

       // 出力素子値組をＱの確率に従って発生する。
       random_number = rand();
       right_boundary = 0;
       for ( output_pattern = 0; output_pattern < NUM_OUTPUT_PATTERN; output_pattern++ )
	   {
	       left_boundary = right_boundary;
	       right_boundary = left_boundary + (int)(q[output_pattern][input_pattern] * RAND_MAX);
	       if ( (random_number < right_boundary) && (random_number > left_boundary) )
	       break;
	   }
       // output_pattern の２進数表現が出力値組となる。
       // この出力値組をボルツマンマシンへの学習目標出力として設定する。
       tmp = output_pattern;
       for ( i = NUM_INPUT+NUM_HIDDEN+1; i < NUM_INPUT+NUM_HIDDEN+NUM_OUTPUT+1; i++ )
	   {
           x[i] = tmp % 2;
	       tmp = tmp / 2;
	   }

       // 固定した入出力素子値の下で隠れ素子値を NUM_UPDATE 回更新する。
       for ( iupdate = 0; iupdate < NUM_UPDATE; iupdate++ )
	   {
	       // 隠れ素子値の更新。
           for ( j = NUM_INPUT+1; j < NUM_INPUT+1+NUM_HIDDEN; j++ )
	       {
               net_input = 0;
               for ( i = 0; i < total_num_of_units+1; i++ )
	           {
                    net_input = net_input + w[i][j] * x[i];
               }
	           // テーブルに格納したシグモイド関数値の利用。
	           inet_input = (int)(net_input * 5) + 50;
               if ( inet_input > 99 ) inet_input = 99;
	           else if ( inet_input < 0 ) inet_input = 0;
	           if ( rand() < sigmoid_table[inet_input] ) x[j] = 1;
	           else x[j] = 0; 
           }

	       // 結線の両側の素子が同時に１になる頻度。
           for ( i = 0; i < total_num_of_units +1; i++ )
           {
               for ( j = 0; j < i; j++ ) 
	           {
		           if ( a[i][j] == 1 )
	               wp[i][j] = wp[i][j] + x[i] * x[j];
               }
	       }

       } // for ( iupdate = 0; iupdate < NUM_UPDATE; iupdate++ )

	   // 入力素子値固定、出力素子値自由の下で隠れ素子値と出力素子値を NUM_UPDATE 回更新する。
       for ( iupdate = 0; iupdate < NUM_UPDATE; iupdate++ )
	   {
	       // 隠れ素子値と出力素子値の更新。
           for ( j = NUM_INPUT+1; j < total_num_of_units+1; j++ )
	       {
	           net_input = 0;
               for ( i = 0; i < total_num_of_units+1; i++ )
	           {
                   net_input = net_input + w[i][j] * x[i];
               }
               // テーブルに格納したシグモイド関数値の利用。
	           inet_input = (int)(net_input * 5) + 50;
               if ( inet_input > 99 ) inet_input = 99;
	           else if ( inet_input < 0 ) inet_input = 0;
	           if ( rand() < sigmoid_table[inet_input] ) x[j] = 1;
	           else x[j] = 0; 
	       }

           // 結線の両側の素子が同時に１になる確率。
           for ( i = 0; i < total_num_of_units +1; i++ )
	       {
               for ( j = 0; j < i; j++ ) 
	           {
		           if ( a[i][j] == 1 )
		           wn[i][j] = wn[i][j] + x[i] * x[j];
               }
	       }

           // 出現した出力素子値組（出力値組を２進数とみて１０進数表現へ）。
           output_pattern = 0;
           for ( i = NUM_INPUT+NUM_HIDDEN+NUM_OUTPUT; i > NUM_INPUT+NUM_HIDDEN; i-- )
	       {
               output_pattern = output_pattern * 2 + x[i];
	       }
	       // 出現した出力素子値組の頻度を記録。
	       p[output_pattern][input_pattern] = p[output_pattern][input_pattern] + 1;
	   } // for ( iupdate = 0; iupdate < NUM_UPDATE; iupdate++ )

       // 出現した出力素子値組の頻度を正規化。
       for ( i = 0; i < NUM_OUTPUT_PATTERN; i++ )
       {
           p[i][input_pattern] = p[i][input_pattern] / (float)NUM_UPDATE;
	   }

       // 重みの修正。
       for ( i = 0; i < total_num_of_units +1; i++ )
       {
           for ( j = 0; j < i; j++ ) 
           {
               if ( a[i][j] == 1 )
               {
                  w[i][j] = w[i][j] + epsilon * (float)(wp[i][j] - wn[i][j]) / (float)NUM_UPDATE;
	              w[j][i] = w[i][j];
	           }
	       }
	   }

       // 誤差の評価。
       error_for_each_input = 0;
       for ( j = 0; j < NUM_OUTPUT_PATTERN; j++ )
	   {
	       if ( q[j][input_pattern] != 0 )
           error_for_each_input = error_for_each_input + 
	       q[j][input_pattern] * (float)log( (double)(q[j][input_pattern] / (p[j][input_pattern] + 0.00001)) );
	   }
       printf( "学習回数 = %d, 入力素子値組NO. = %d, 誤差 = %f \n", ilearn, input_pattern, error_for_each_input ); 

   } // 学習の繰り返しループの終了。

// 学習によって形成されたボルツマンマシンが
// 各入力素子値組に対して各出力素子値組を生成する確率。
// 配列の初期化。
       for ( i = 0; i < NUM_OUTPUT_PATTERN; i++ )
         {
          for ( j = 0; j < NUM_INPUT_PATTERN; j++ ) 
            {
             p[i][j] = 0;
            }
	 }

// 入力素子値組に関するループ。
    for ( input_pattern = 0; input_pattern < NUM_INPUT_PATTERN; input_pattern++ )
      {
       // input_pattern の２進数表現が入力値組となる。
       // この入力値組をボルツマンマシンへの入力として設定する。
       tmp = input_pattern;
       for ( i = 1; i < NUM_INPUT+1; i++ )
         {
          x[i] = tmp % 2;
	  tmp = tmp / 2;
         }
       // 閾値用に x[0] = 1.0 とする。
       x[0] = 1;

       // 入力素子値固定、出力素子値自由の下で隠れ素子値と出力素子値を NUM_UPDATE 回更新する。
       for ( iupdate = 0; iupdate < NUM_UPDATE; iupdate++ )
         {
	  // 隠れ素子値と出力素子値の更新。
          for ( j = NUM_INPUT+1; j < total_num_of_units+1; j++ )
            {
             net_input = 0;
             for ( i = 0; i < total_num_of_units+1; i++ )
               {
                net_input = net_input + w[i][j] * x[i];
               }
             // テーブルに格納したシグモイド関数値の利用。
	     inet_input = (int)(net_input * 5) + 50;
	     if ( inet_input > 99 ) inet_input = 99;
	     else if ( inet_input < 0 ) inet_input = 0;
	     if ( rand() < sigmoid_table[inet_input] ) x[j] = 1;
	     else x[j] = 0; 
	    }

	  // 出現した出力素子値組（出力値組を２進数とみて１０進数表現へ）。
          output_pattern = 0;
          for ( i = NUM_INPUT+NUM_HIDDEN+NUM_OUTPUT; i > NUM_INPUT+NUM_HIDDEN; i-- )
            {
             output_pattern = output_pattern * 2 + x[i];
            }
	  // 出現した出力素子値組の頻度を記録。
	  p[output_pattern][input_pattern] = p[output_pattern][input_pattern] + 1;

	 } // for ( iupdate = 0; iupdate < NUM_UPDATE; iupdate++ )

      } // 入力素子値組に関するループを終了。

    // 出現した出力素子値組の頻度を正規化。
    for ( i = 0; i < NUM_OUTPUT_PATTERN; i++ )
      {
       for ( j = 0; j < NUM_INPUT_PATTERN; j++ ) 
         {
          p[i][j] = p[i][j] / (float)NUM_UPDATE;
  	 }
      }

// 学習によって形成されたボルツマンマシンが
// 各入力素子値組に対して各出力素子値組を生成する確率を表示。
      printf( "\n" );
      printf( "学習結果の確率行列Ｐ(各入力値組に対する出力値組の出現確率):\n");
      printf( "行列Ｐでは列が入力値組、行が出力値組を表す(p[output_pattern][input_pattern])。\n");
       for ( i = 0; i < NUM_OUTPUT_PATTERN; i++ )
	 {
          for ( j = 0; j < NUM_INPUT_PATTERN; j++ ) 
            {
             printf(" %6.3f ", p[i][j] );
	    }
          printf( "\n" );
	 }

// 学習によって形成されたボルツマンマシンの結線重みの表示。
       printf( "結線の重みを示す行列Ｗ:\n");
       for ( i = 0; i < total_num_of_units +1; i++ )
         {
          printf( "第 %d 行:   ", i );
          for ( j = 0; j < total_num_of_units+1; j++ ) 
            {
             printf( " %6.3f ", w[i][j] );
            }
          printf( "\n" );
	 }

// 学習によって形成されたボルツマンマシンが生成する確率Ｐと学習目標の確率Ｑの誤差を表示。
       error = 0;
       for ( i = 0; i < NUM_INPUT_PATTERN; i++ )
         {
          error_for_each_input = 0;
          for ( j = 0; j < NUM_OUTPUT_PATTERN; j++ )
            {
	     if ( q[j][i] != 0 )
	        error_for_each_input = error_for_each_input + 
	                              q[j][i] * (float)log( (double)(q[j][i] / (p[j][i] + 0.00001)) );
	    }
	  error = error + qin[i] * error_for_each_input;
	  }
        printf( "ＰとＱの誤差 = %f \n", error ); 

}

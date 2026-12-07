<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
<meta name="viewport" content="width=device-width">
<meta name="theme-color" content="#222" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#222" media="(prefers-color-scheme: dark)"><meta name="generator" content="Hexo 8.1.1">

  <link rel="apple-touch-icon" sizes="180x180" href="/images/apple-touch-icon-next.png">
  <link rel="icon" type="image/png" sizes="32x32" href="/images/favicon-32x32-next.png">
  <link rel="icon" type="image/png" sizes="16x16" href="/images/favicon-16x16-next.png">
  <link rel="mask-icon" href="/images/logo.svg" color="#222">
  <meta name="google-site-verification" content="google44f1d3cdcc68a4ab">

<link rel="stylesheet" href="/css/main.css">



<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/7.0.0/css/all.min.css" integrity="sha256-VHqXKFhhMxcpubYf9xiWdCiojEbY9NexQ4jh8AxbvcM=" crossorigin="anonymous">
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/animate.css/3.1.1/animate.min.css" integrity="sha256-PR7ttpcvz8qrF57fur/yAx1qXMFJeJFiA6pSzWi0OIE=" crossorigin="anonymous">

<script class="next-config" data-name="main" type="application/json">{"hostname":"glerium.github.io","root":"/","images":"/images","scheme":"Pisces","darkmode":true,"version":"8.27.0","exturl":false,"sidebar":{"position":"left","width_expanded":320,"width_dual_column":240,"display":"post","padding":18,"offset":12},"hljswrap":true,"codeblock":{"theme":{"light":"default","dark":"stackoverflow-dark"},"prism":{"light":"prism","dark":"prism-dark"},"copy_button":{"enable":false,"style":null},"fold":{"enable":false,"height":500},"language":false},"bookmark":{"enable":false,"color":"#222","save":"auto"},"mediumzoom":false,"lazyload":false,"pangu":false,"comments":{"style":"tabs","active":null,"storage":true,"lazyload":false,"nav":null},"stickytabs":false,"motion":{"enable":true,"async":false,"duration":200,"transition":{"menu_item":"fadeInDown","post_block":"fadeIn","post_header":"fadeInDown","post_body":"fadeInDown","coll_header":"fadeInLeft","sidebar":"fadeInUp"}},"i18n":{"placeholder":"搜索...","empty":"没有找到任何搜索结果：${query}","hits_time":"找到 ${hits} 个搜索结果（用时 ${time} 毫秒）","hits":"找到 ${hits} 个搜索结果"},"path":"/search.json","localsearch":{"enable":true,"top_n_per_article":1,"unescape":false,"preload":false}}</script><script src="/js/config.js" defer></script>

    <meta name="description" content="1. 背景 在 Ascend 950 (A5) 芯片上，部分 profiling 工具展示的指令级 cycle 数据可能来自静态查表，适合观察指令组成，但无法完整反映实际运行时的 pipeline stall、同步等待、访存延迟以及跨核通信开销。 为了测量代码在硬件上的实际执行周期，可以使用：  GetSystemCycle() 读取硬件 cycle； PipeBarrier&lt;PIPE_AL">
<meta property="og:type" content="article">
<meta property="og:title" content="Ascend C Printf 上板时延测量工作流">
<meta property="og:url" content="https://glerium.github.io/2026/07/16/ascendc/debug-printf-timing/index.html">
<meta property="og:site_name" content="Glerium&#39;s Blog">
<meta property="og:description" content="1. 背景 在 Ascend 950 (A5) 芯片上，部分 profiling 工具展示的指令级 cycle 数据可能来自静态查表，适合观察指令组成，但无法完整反映实际运行时的 pipeline stall、同步等待、访存延迟以及跨核通信开销。 为了测量代码在硬件上的实际执行周期，可以使用：  GetSystemCycle() 读取硬件 cycle； PipeBarrier&lt;PIPE_AL">
<meta property="og:locale" content="zh_CN">
<meta property="article:published_time" content="2026-07-16T12:26:00.000Z">
<meta property="article:modified_time" content="2026-07-20T13:07:14.000Z">
<meta property="article:author" content="glerium">
<meta property="article:tag" content="AI Infra">
<meta property="article:tag" content="Ascend C">
<meta property="article:tag" content="使用文档">
<meta property="article:tag" content="含AI生成">
<meta property="article:tag" content="算子开发">
<meta name="twitter:card" content="summary">


<link rel="canonical" href="https://glerium.github.io/2026/07/16/ascendc/debug-printf-timing/">


<script class="next-config" data-name="page" type="application/json">{"sidebar":"","isHome":false,"isPost":true,"lang":"zh-CN","comments":true,"permalink":"https://glerium.github.io/2026/07/16/ascendc/debug-printf-timing/","path":"2026/07/16/ascendc/debug-printf-timing/","title":"Ascend C Printf 上板时延测量工作流"}</script>

<script class="next-config" data-name="calendar" type="application/json">""</script>
<title>Ascend C Printf 上板时延测量工作流 | Glerium's Blog</title>
  
    <script async src="https://www.googletagmanager.com/gtag/js?id=G-P8MWPQK9PH"></script>
  <script class="next-config" data-name="google_analytics" type="application/json">{"tracking_id":"G-P8MWPQK9PH","only_pageview":false,"measure_protocol_api_secret":null}</script>
  <script src="/js/third-party/analytics/google-analytics.js" defer></script>








  
  <script src="https://cdnjs.cloudflare.com/ajax/libs/animejs/3.2.1/anime.min.js" integrity="sha256-XL2inqUJaslATFnHdJOi9GfQ60on8Wx1C2H8DYiN1xY=" crossorigin="anonymous" defer></script>
<script src="/js/utils.js" defer></script><script src="/js/motion.js" defer></script><script src="/js/sidebar.js" defer></script><script src="/js/next-boot.js" defer></script>

  <script src="https://cdnjs.cloudflare.com/ajax/libs/hexo-generator-searchdb/1.5.0/search.js" integrity="sha256-xFC6PJ82SL9b3WkGjFavNiA9gm5z6UBxWPiu4CYjptg=" crossorigin="anonymous" defer></script>
<script src="/js/third-party/search/local-search.js" defer></script>







  




  

  <script class="next-config" data-name="enableMath" type="application/json">true</script><link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.css" integrity="sha256-UF1fgpAiu3tPJN/uCqEUHNe7pnr+QR0SQDNfgglgtcM=" crossorigin="anonymous">



  <noscript>
    <link rel="stylesheet" href="/css/noscript.css">
  </noscript>
<!-- hexo injector head_end start -->
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.12.0/dist/katex.min.css">

<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/hexo-math@4.0.0/dist/style.css">
<!-- hexo injector head_end end --></head>

<body itemscope itemtype="http://schema.org/WebPage" class="use-motion">
  <div class="headband"></div>

  <main class="main">
    <div class="column">
      <header class="header" itemscope itemtype="http://schema.org/WPHeader"><div class="site-brand-container">
  <div class="site-nav-toggle">
    <div class="toggle" aria-label="切换导航栏" role="button">
        <span class="toggle-line"></span>
        <span class="toggle-line"></span>
        <span class="toggle-line"></span>
    </div>
  </div>

  <div class="site-meta">

    <a href="/" class="brand" rel="start">
      <i class="logo-line"></i>
      <p class="site-title">Glerium's Blog</p>
      <i class="logo-line"></i>
    </a>
  </div>

  <div class="site-nav-right">
    <div class="toggle popup-trigger" aria-label="搜索" role="button">
        <i class="fa fa-search fa-fw fa-lg"></i>
    </div>
  </div>
</div>



<nav class="site-nav">
  <ul class="main-menu menu"><li class="menu-item menu-item-home"><a href="/" rel="section"><i class="fa fa-home fa-fw"></i>首页</a></li><li class="menu-item menu-item-about"><a href="/about/" rel="section"><i class="fa fa-user fa-fw"></i>关于</a></li><li class="menu-item menu-item-tags"><a href="/tags/" rel="section"><i class="fa fa-tags fa-fw"></i>标签</a></li><li class="menu-item menu-item-categories"><a href="/categories/" rel="section"><i class="fa fa-th fa-fw"></i>分类</a></li><li class="menu-item menu-item-archives"><a href="/archives/" rel="section"><i class="fa fa-archive fa-fw"></i>归档</a></li>
      <li class="menu-item menu-item-search">
        <a role="button" class="popup-trigger"><i class="fa fa-search fa-fw"></i>搜索
        </a>
      </li>
  </ul>
</nav>



  <div class="search-pop-overlay">
    <div class="popup search-popup">
      <div class="search-header">
        <span class="search-icon">
          <i class="fa fa-search"></i>
        </span>
        <div class="search-input-container">
          <input autocomplete="off" autocapitalize="off" maxlength="80"
                placeholder="搜索..." spellcheck="false"
                type="search" class="search-input">
        </div>
        <span class="popup-btn-close" role="button">
          <i class="fa fa-times-circle"></i>
        </span>
      </div>
      <div class="search-result-container">
        <div class="search-result-icon">
          <i class="fa fa-spinner fa-pulse fa-5x"></i>
        </div>
      </div>
    </div>
  </div>

</header>
        
  
  <aside class="sidebar">

    <div class="sidebar-inner sidebar-nav-active sidebar-toc-active">
      <ul class="sidebar-nav">
        <li class="sidebar-nav-toc">
          文章目录
        </li>
        <li class="sidebar-nav-overview">
          站点概览
        </li>
      </ul>

      <div class="sidebar-panel-container">
        <!--noindex-->
        <div class="post-toc-wrap sidebar-panel">
            <div class="post-toc animated"><ol class="nav"><li class="nav-item nav-level-2"><a class="nav-link" href="#1-%E8%83%8C%E6%99%AF"><span class="nav-number">1.</span> <span class="nav-text">1. 背景</span></a></li><li class="nav-item nav-level-2"><a class="nav-link" href="#2-%E5%9F%BA%E6%9C%AC%E6%B5%8B%E9%87%8F%E6%96%B9%E6%B3%95"><span class="nav-number">2.</span> <span class="nav-text">2. 基本测量方法</span></a></li><li class="nav-item nav-level-2"><a class="nav-link" href="#3-Probe-%E7%AE%A1%E7%90%86%E6%96%B9%E5%BC%8F"><span class="nav-number">3.</span> <span class="nav-text">3. Probe 管理方式</span></a></li><li class="nav-item nav-level-2"><a class="nav-link" href="#4-%E8%BE%93%E5%87%BA%E8%8C%83%E5%9B%B4%E6%8E%A7%E5%88%B6"><span class="nav-number">4.</span> <span class="nav-text">4. 输出范围控制</span></a></li><li class="nav-item nav-level-2"><a class="nav-link" href="#5-%E5%BC%82%E6%AD%A5%E8%BE%B9%E7%95%8C%E5%8E%9F%E5%88%99"><span class="nav-number">5.</span> <span class="nav-text">5. 异步边界原则</span></a><ol class="nav-child"><li class="nav-item nav-level-3"><a class="nav-link" href="#5-1-%E7%94%9F%E4%BA%A7%E9%98%B6%E6%AE%B5"><span class="nav-number">5.1.</span> <span class="nav-text">5.1 生产阶段</span></a></li><li class="nav-item nav-level-3"><a class="nav-link" href="#5-2-%E6%B6%88%E8%B4%B9%E9%98%B6%E6%AE%B5"><span class="nav-number">5.2.</span> <span class="nav-text">5.2 消费阶段</span></a></li><li class="nav-item nav-level-3"><a class="nav-link" href="#5-3-%E5%A4%96%E5%B1%82%E6%B5%8B%E9%87%8F%E4%B8%8E%E5%86%85%E9%83%A8%E6%B5%8B%E9%87%8F%E7%9A%84%E5%8C%BA%E5%88%AB"><span class="nav-number">5.3.</span> <span class="nav-text">5.3 外层测量与内部测量的区别</span></a></li></ol></li><li class="nav-item nav-level-2"><a class="nav-link" href="#6-%E7%BB%9D%E5%AF%B9-Cycle-%E5%AF%B9%E9%BD%90"><span class="nav-number">6.</span> <span class="nav-text">6. 绝对 Cycle 对齐</span></a></li><li class="nav-item nav-level-2"><a class="nav-link" href="#7-Probe-%E8%AE%BE%E8%AE%A1%E5%BB%BA%E8%AE%AE"><span class="nav-number">7.</span> <span class="nav-text">7. Probe 设计建议</span></a></li><li class="nav-item nav-level-2"><a class="nav-link" href="#8-Warmup-%E4%B8%8E%E8%BE%93%E5%87%BA%E6%8A%91%E5%88%B6"><span class="nav-number">8.</span> <span class="nav-text">8. Warmup 与输出抑制</span></a><ol class="nav-child"><li class="nav-item nav-level-3"><a class="nav-link" href="#8-1-%E4%B8%BA%E4%BB%80%E4%B9%88%E8%87%B3%E5%B0%91%E9%9C%80%E8%A6%81%E4%B8%80%E6%AC%A1-Warmup"><span class="nav-number">8.1.</span> <span class="nav-text">8.1 为什么至少需要一次 Warmup</span></a></li><li class="nav-item nav-level-3"><a class="nav-link" href="#8-2-%E4%B8%BA%E4%BB%80%E4%B9%88%E9%9C%80%E8%A6%81%E6%8A%91%E5%88%B6-Warmup-%E8%BE%93%E5%87%BA"><span class="nav-number">8.2.</span> <span class="nav-text">8.2 为什么需要抑制 Warmup 输出</span></a></li><li class="nav-item nav-level-3"><a class="nav-link" href="#8-3-BSA-Benchmark-%E4%B8%AD%E7%9A%84%E5%AE%9E%E7%8E%B0"><span class="nav-number">8.3.</span> <span class="nav-text">8.3 BSA Benchmark 中的实现</span></a></li><li class="nav-item nav-level-3"><a class="nav-link" href="#8-4-%E9%9C%80%E8%A6%81%E5%8C%85%E5%90%AB%E7%9A%84%E5%A4%B4%E6%96%87%E4%BB%B6"><span class="nav-number">8.4.</span> <span class="nav-text">8.4 需要包含的头文件</span></a></li></ol></li><li class="nav-item nav-level-2"><a class="nav-link" href="#9-Warmup-%E8%BE%93%E5%87%BA%E6%8A%91%E5%88%B6%E7%9A%84%E5%B8%B8%E8%A7%81%E9%99%B7%E9%98%B1"><span class="nav-number">9.</span> <span class="nav-text">9. Warmup 输出抑制的常见陷阱</span></a><ol class="nav-child"><li class="nav-item nav-level-3"><a class="nav-link" href="#9-1-%E5%AE%8C%E5%85%A8%E4%B8%8D%E8%BF%9B%E8%A1%8C-Warmup"><span class="nav-number">9.1.</span> <span class="nav-text">9.1 完全不进行 Warmup</span></a></li><li class="nav-item nav-level-3"><a class="nav-link" href="#9-2-Warmup-%E5%BE%AA%E7%8E%AF%E7%BB%93%E6%9D%9F%E5%90%8E%E4%B8%8D%E8%BF%9B%E8%A1%8C-Stream-%E5%90%8C%E6%AD%A5"><span class="nav-number">9.2.</span> <span class="nav-text">9.2 Warmup 循环结束后不进行 Stream 同步</span></a></li><li class="nav-item nav-level-3"><a class="nav-link" href="#9-3-Stream-%E5%90%8C%E6%AD%A5%E5%AE%8C%E6%88%90%E5%90%8E%E7%AB%8B%E5%8D%B3%E6%81%A2%E5%A4%8D-Stdout"><span class="nav-number">9.3.</span> <span class="nav-text">9.3 Stream 同步完成后立即恢复 Stdout</span></a></li><li class="nav-item nav-level-3"><a class="nav-link" href="#9-4-%E9%87%8D%E5%AE%9A%E5%90%91%E5%89%8D%E6%B2%A1%E6%9C%89%E8%B0%83%E7%94%A8-fflush"><span class="nav-number">9.4.</span> <span class="nav-text">9.4 重定向前没有调用 fflush</span></a></li><li class="nav-item nav-level-3"><a class="nav-link" href="#9-5-%E5%BC%82%E5%B8%B8%E8%BF%94%E5%9B%9E%E6%97%B6%E6%B2%A1%E6%9C%89%E6%81%A2%E5%A4%8D-Stdout"><span class="nav-number">9.5.</span> <span class="nav-text">9.5 异常返回时没有恢复 Stdout</span></a></li><li class="nav-item nav-level-3"><a class="nav-link" href="#9-6-%E5%8F%AA%E8%BF%90%E8%A1%8C%E4%B8%80%E6%AC%A1%E5%B0%B1%E4%B8%8B%E7%BB%93%E8%AE%BA"><span class="nav-number">9.6.</span> <span class="nav-text">9.6 只运行一次就下结论</span></a></li></ol></li><li class="nav-item nav-level-2"><a class="nav-link" href="#10-%E7%BC%96%E8%AF%91%E4%B8%8E%E8%BF%90%E8%A1%8C%E5%BB%BA%E8%AE%AE"><span class="nav-number">10.</span> <span class="nav-text">10. 编译与运行建议</span></a></li><li class="nav-item nav-level-2"><a class="nav-link" href="#11-%E6%95%B0%E6%8D%AE%E8%A7%A3%E8%AF%BB"><span class="nav-number">11.</span> <span class="nav-text">11. 数据解读</span></a><ol class="nav-child"><li class="nav-item nav-level-3"><a class="nav-link" href="#11-1-%E9%98%B6%E6%AE%B5%E8%80%97%E6%97%B6"><span class="nav-number">11.1.</span> <span class="nav-text">11.1 阶段耗时</span></a></li><li class="nav-item nav-level-3"><a class="nav-link" href="#11-2-%E7%AD%89%E5%BE%85%E5%8D%A0%E6%AF%94"><span class="nav-number">11.2.</span> <span class="nav-text">11.2 等待占比</span></a></li><li class="nav-item nav-level-3"><a class="nav-link" href="#11-3-%E8%AE%A1%E7%AE%97%E5%8D%A0%E6%AF%94"><span class="nav-number">11.3.</span> <span class="nav-text">11.3 计算占比</span></a></li><li class="nav-item nav-level-3"><a class="nav-link" href="#11-4-Pipeline-Gap"><span class="nav-number">11.4.</span> <span class="nav-text">11.4 Pipeline Gap</span></a></li><li class="nav-item nav-level-3"><a class="nav-link" href="#11-5-%E7%BB%93%E6%9E%9C%E6%B3%A2%E5%8A%A8"><span class="nav-number">11.5.</span> <span class="nav-text">11.5 结果波动</span></a></li></ol></li><li class="nav-item nav-level-2"><a class="nav-link" href="#12-%E6%B3%A8%E6%84%8F%E4%BA%8B%E9%A1%B9"><span class="nav-number">12.</span> <span class="nav-text">12. 注意事项</span></a></li></ol></div>
        </div>
        <!--/noindex-->

        <div class="site-overview-wrap sidebar-panel">
          <div class="site-author animated" itemprop="author" itemscope itemtype="http://schema.org/Person">
    <img class="site-author-image" itemprop="image" alt="glerium"
      src="/avatar.webp">
  <p class="site-author-name" itemprop="name">glerium</p>
  <div class="site-description" itemprop="description"></div>
</div>
<div class="site-state-wrap animated">
  <nav class="site-state">
      <div class="site-state-item site-state-posts">
        <a href="/archives/">
          <span class="site-state-item-count">59</span>
          <span class="site-state-item-name">日志</span>
        </a>
      </div>
      <div class="site-state-item site-state-categories">
          <a href="/categories/">
        <span class="site-state-item-count">6</span>
        <span class="site-state-item-name">分类</span></a>
      </div>
      <div class="site-state-item site-state-tags">
          <a href="/tags/">
        <span class="site-state-item-count">52</span>
        <span class="site-state-item-name">标签</span></a>
      </div>
  </nav>
</div>
  <div class="links-of-author animated">
      <span class="links-of-author-item">
        <a href="https://github.com/glerium" title="GitHub → https:&#x2F;&#x2F;github.com&#x2F;glerium" rel="noopener me" target="_blank"><i class="fab fa-github fa-fw"></i>GitHub</a>
      </span>
      <span class="links-of-author-item">
        <a href="mailto:wzl19371@qq.com" title="E-Mail → mailto:wzl19371@qq.com" rel="noopener me" target="_blank"><i class="fa fa-envelope fa-fw"></i>E-Mail</a>
      </span>
  </div>

        </div>
      </div>
    </div>

    
  </aside>


    </div>

    <div class="main-inner post posts-expand">


  


<div class="post-block">
  
  

  <article itemscope itemtype="http://schema.org/Article" class="post-content" lang="zh-CN">
    <link itemprop="mainEntityOfPage" href="https://glerium.github.io/2026/07/16/ascendc/debug-printf-timing/">

    <span hidden itemprop="author" itemscope itemtype="http://schema.org/Person">
      <meta itemprop="image" content="/avatar.webp">
      <meta itemprop="name" content="glerium">
    </span>

    <span hidden itemprop="publisher" itemscope itemtype="http://schema.org/Organization">
      <meta itemprop="name" content="Glerium's Blog">
      <meta itemprop="description" content="">
    </span>

    <span hidden itemprop="post" itemscope itemtype="http://schema.org/CreativeWork">
      <meta itemprop="name" content="Ascend C Printf 上板时延测量工作流 | Glerium's Blog">
      <meta itemprop="description" content="">
    </span>
      <header class="post-header">
        <h1 class="post-title" itemprop="name headline">
          Ascend C Printf 上板时延测量工作流
        </h1>

        <div class="post-meta-container">
          <div class="post-meta">
    <span class="post-meta-item">
      <span class="post-meta-item-icon">
        <i class="far fa-calendar"></i>
      </span>
      <span class="post-meta-item-text">发表于</span>

      <time title="创建时间：2026-07-16 20:26:00" itemprop="dateCreated datePublished" datetime="2026-07-16T20:26:00+08:00">2026-07-16</time>
    </span>
    <span class="post-meta-item">
      <span class="post-meta-item-icon">
        <i class="far fa-calendar-check"></i>
      </span>
      <span class="post-meta-item-text">更新于</span>
      <time title="修改时间：2026-07-20 21:07:14" itemprop="dateModified" datetime="2026-07-20T21:07:14+08:00">2026-07-20</time>
    </span>
    <span class="post-meta-item">
      <span class="post-meta-item-icon">
        <i class="far fa-folder"></i>
      </span>
      <span class="post-meta-item-text">分类于</span>
        <span itemprop="about" itemscope itemtype="http://schema.org/Thing">
          <a href="/categories/%E5%AD%A6%E4%B9%A0%E7%AC%94%E8%AE%B0/" itemprop="url" rel="index"><span itemprop="name">学习笔记</span></a>
        </span>
    </span>

  
    <span id="/2026/07/16/ascendc/debug-printf-timing/" class="post-meta-item twikoo_visitors" data-flag-title="Ascend C Printf 上板时延测量工作流" title="阅读次数">
      <span class="post-meta-item-icon">
        <i class="far fa-eye"></i>
      </span>
      <span class="post-meta-item-text">阅读次数：</span>
      <span id="twikoo_visitors"></span>
    </span>
  
    <span class="post-meta-break"></span>
    <span class="post-meta-item" title="本文字数">
      <span class="post-meta-item-icon">
        <i class="far fa-file-word"></i>
      </span>
      <span class="post-meta-item-text">本文字数：</span>
      <span>10k</span>
    </span>
    <span class="post-meta-item" title="阅读时长">
      <span class="post-meta-item-icon">
        <i class="far fa-clock"></i>
      </span>
      <span class="post-meta-item-text">阅读时长 &asymp;</span>
      <span>9 分钟</span>
    </span>
</div>

        </div>
      </header>

    
    
    
    <div class="post-body" itemprop="articleBody"><h2 id="1-背景">1. 背景</h2>
<p>在 Ascend 950 (A5) 芯片上，部分 profiling 工具展示的指令级 cycle 数据可能来自静态查表，适合观察指令组成，但无法完整反映实际运行时的 pipeline stall、同步等待、访存延迟以及跨核通信开销。</p>
<p>为了测量代码在硬件上的实际执行周期，可以使用：</p>
<ul>
<li><code>GetSystemCycle()</code> 读取硬件 cycle；</li>
<li><code>PipeBarrier&lt;PIPE_ALL&gt;()</code> 排空相关流水线；</li>
<li><code>printf</code> 输出开始时间、结束时间和持续周期。</li>
</ul>
<p>该方法适合定位某段代码的真实耗时，以及不同执行阶段之间的等待和流水间隙。</p>
<span id="more"></span>
<hr>
<h2 id="2-基本测量方法">2. 基本测量方法</h2>
<p>在需要测量的代码前后加入以下逻辑：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br><span class="line">4</span><br><span class="line">5</span><br><span class="line">6</span><br><span class="line">7</span><br><span class="line">8</span><br><span class="line">9</span><br><span class="line">10</span><br><span class="line">11</span><br><span class="line">12</span><br></pre></td><td class="code"><pre><span class="line"><span class="built_in">PipeBarrier</span>&lt;PIPE_ALL&gt;();  <span class="comment">// 等待前序操作完成</span></span><br><span class="line"><span class="type">uint64_t</span> start = <span class="built_in">GetSystemCycle</span>();</span><br><span class="line"></span><br><span class="line"><span class="comment">// ... 被测代码 ...</span></span><br><span class="line"></span><br><span class="line"><span class="built_in">PipeBarrier</span>&lt;PIPE_ALL&gt;();  <span class="comment">// 等待被测操作完成</span></span><br><span class="line"><span class="type">uint64_t</span> end = <span class="built_in">GetSystemCycle</span>();</span><br><span class="line"></span><br><span class="line"><span class="keyword">if</span> (<span class="built_in">GetBlockIdx</span>() == <span class="number">0</span>) &#123;</span><br><span class="line">    <span class="built_in">printf</span>(<span class="string">&quot;[PROBE_NAME] start=%lu end=%lu dur=%lu\n&quot;</span>,</span><br><span class="line">        start, end, end - start);</span><br><span class="line">&#125;</span><br></pre></td></tr></table></figure>
<p>其中：</p>
<ul>
<li>第一个 <code>PipeBarrier&lt;PIPE_ALL&gt;()</code> 用于排空前序流水，避免前面的异步操作计入测量区间；</li>
<li>第二个 <code>PipeBarrier&lt;PIPE_ALL&gt;()</code> 用于等待被测操作真正完成；</li>
<li><code>start</code> 和 <code>end</code> 为绝对 cycle；</li>
<li><code>dur</code> 为被测区间的持续周期；</li>
<li><code>PROBE_NAME</code> 应替换为能够描述测量内容的标签。</li>
</ul>
<p>需要注意，<code>PipeBarrier&lt;PIPE_ALL&gt;()</code> 本身会改变代码原有的流水执行方式。因此，这种测量更适合定位局部阶段耗时，而不应认为加入 probe 后的整体执行时序与原程序完全一致。</p>
<hr>
<h2 id="3-Probe-管理方式">3. Probe 管理方式</h2>
<p>建议所有 probe 默认关闭，并使用统一格式管理：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br><span class="line">4</span><br><span class="line">5</span><br><span class="line">6</span><br><span class="line">7</span><br><span class="line">8</span><br><span class="line">9</span><br><span class="line">10</span><br><span class="line">11</span><br><span class="line">12</span><br><span class="line">13</span><br><span class="line">14</span><br><span class="line">15</span><br><span class="line">16</span><br></pre></td><td class="code"><pre><span class="line"><span class="meta">#<span class="keyword">if</span> 0  <span class="comment">// TIMING_PROBE: PROBE_NAME</span></span></span><br><span class="line"><span class="built_in">PipeBarrier</span>&lt;PIPE_ALL&gt;();</span><br><span class="line"><span class="type">uint64_t</span> probeStart = <span class="built_in">GetSystemCycle</span>();</span><br><span class="line"><span class="meta">#<span class="keyword">endif</span></span></span><br><span class="line"></span><br><span class="line"><span class="comment">// ... 被测代码 ...</span></span><br><span class="line"></span><br><span class="line"><span class="meta">#<span class="keyword">if</span> 0  <span class="comment">// TIMING_PROBE: PROBE_NAME</span></span></span><br><span class="line"><span class="built_in">PipeBarrier</span>&lt;PIPE_ALL&gt;();</span><br><span class="line"><span class="type">uint64_t</span> probeEnd = <span class="built_in">GetSystemCycle</span>();</span><br><span class="line"></span><br><span class="line"><span class="keyword">if</span> (<span class="built_in">GetBlockIdx</span>() == <span class="number">0</span>) &#123;</span><br><span class="line">    <span class="built_in">printf</span>(<span class="string">&quot;[PROBE_NAME] start=%lu end=%lu dur=%lu\n&quot;</span>,</span><br><span class="line">        probeStart, probeEnd, probeEnd - probeStart);</span><br><span class="line">&#125;</span><br><span class="line"><span class="meta">#<span class="keyword">endif</span></span></span><br></pre></td></tr></table></figure>
<p>需要启用某个 probe 时，将对应的：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br></pre></td><td class="code"><pre><span class="line"><span class="meta">#<span class="keyword">if</span> 0</span></span><br></pre></td></tr></table></figure>
<p>改为：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br></pre></td><td class="code"><pre><span class="line"><span class="meta">#<span class="keyword">if</span> 1</span></span><br></pre></td></tr></table></figure>
<p>使用时应注意：</p>
<ol>
<li>每次只启用一个 probe；</li>
<li>同一 probe 的开始和结束部分必须同时启用；</li>
<li>所有 probe 使用统一注释格式，便于全局搜索；</li>
<li>调试结束后应恢复为默认关闭状态。</li>
</ol>
<p>例如，可以统一搜索：</p>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br></pre></td><td class="code"><pre><span class="line">TIMING_PROBE:</span><br></pre></td></tr></table></figure>
<p>然后只启用本次需要测量的 probe。</p>
<p>每次只启用一个 probe，可以减少额外 <code>PipeBarrier</code> 和 <code>printf</code> 对执行时序的干扰。</p>
<p>其中，<code>printf</code> 的单次开销实际上很大，虽然在相同环境下通常相对稳定，但多个 probe 同时启用时，前一个 probe 的打印开销会延迟后续代码执行，使后续 probe 的 <code>start</code>、<code>end</code> 以及阶段间的 Pipeline gap 混入额外的 <code>printf</code> 开销，进而污染统计结果。因此，不同 probe 应分别编译或分别运行采集，不能通过一次运行同时启用多个 probe 来还原原始执行时间线。</p>
<hr>
<h2 id="4-输出范围控制">4. 输出范围控制</h2>
<p>为避免多核同时输出大量日志，建议仅让一个 Block 打印：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br></pre></td><td class="code"><pre><span class="line"><span class="keyword">if</span> (<span class="built_in">GetBlockIdx</span>() == <span class="number">0</span>) &#123;</span><br><span class="line">    <span class="built_in">printf</span>(...);</span><br><span class="line">&#125;</span><br></pre></td></tr></table></figure>
<p>需要注意，<code>GetBlockIdx() == 0</code> 仅限制 Block 编号。在同时包含不同核类型或子核的执行模型中，仍可能有多个执行单元满足该条件。</p>
<p>如果代码同时运行在不同核类型或不同子核上，应根据实际执行模型进一步限制输出范围，确保日志来源明确。</p>
<p>需要观察多个 Block 时，可以将 Block 编号加入日志：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br><span class="line">4</span><br></pre></td><td class="code"><pre><span class="line"><span class="type">uint32_t</span> blockIdx = <span class="built_in">GetBlockIdx</span>();</span><br><span class="line"></span><br><span class="line"><span class="built_in">printf</span>(<span class="string">&quot;[PROBE_NAME] block=%u start=%lu end=%lu dur=%lu\n&quot;</span>,</span><br><span class="line">    blockIdx, start, end, end - start);</span><br></pre></td></tr></table></figure>
<p>循环内部的 probe 建议额外输出迭代编号：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br></pre></td><td class="code"><pre><span class="line"><span class="built_in">printf</span>(<span class="string">&quot;[PROBE_NAME] block=%u iter=%u start=%lu end=%lu dur=%lu\n&quot;</span>,</span><br><span class="line">    blockIdx, iter, start, end, end - start);</span><br></pre></td></tr></table></figure>
<p>这样可以区分不同 Block 和不同迭代产生的日志。</p>
<hr>
<h2 id="5-异步边界原则">5. 异步边界原则</h2>
<p>对于包含异步流水、跨核同步或生产者—消费者关系的代码，不应简单地把外层函数调用返回视为阶段完成。</p>
<p>真实边界通常应由以下事件确定：</p>
<ul>
<li>数据生产阶段结束：以数据真正写入目标位置，或同步通知发出为准；</li>
<li>数据消费阶段开始：以等待同步信号返回为准；</li>
<li>异步搬运结束：以对应流水完成或同步事件完成为准；</li>
<li>跨核阶段切换：以 <code>SetCrossCoreSync</code>、<code>WaitCrossCoreSync</code> 等实际同步点为准。</li>
</ul>
<h3 id="5-1-生产阶段">5.1 生产阶段</h3>
<p>例如，一个阶段在计算完成后通过同步信号通知下游：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br><span class="line">4</span><br><span class="line">5</span><br><span class="line">6</span><br><span class="line">7</span><br><span class="line">8</span><br></pre></td><td class="code"><pre><span class="line"><span class="type">uint64_t</span> start = <span class="built_in">GetSystemCycle</span>();</span><br><span class="line"></span><br><span class="line"><span class="comment">// 数据计算、搬运或流水操作</span></span><br><span class="line"><span class="comment">// ...</span></span><br><span class="line"></span><br><span class="line"><span class="built_in">SetCrossCoreSync</span>(flag);</span><br><span class="line"></span><br><span class="line"><span class="type">uint64_t</span> end = <span class="built_in">GetSystemCycle</span>();</span><br></pre></td></tr></table></figure>
<p>该区间测量的是从阶段入口到通知下游可以继续执行的真实时间，而不是某个封装函数在主流程中的局部执行时间。</p>
<h3 id="5-2-消费阶段">5.2 消费阶段</h3>
<p>对于消费阶段，可以在等待同步完成后读取开始时间：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br><span class="line">4</span><br><span class="line">5</span><br><span class="line">6</span><br><span class="line">7</span><br><span class="line">8</span><br></pre></td><td class="code"><pre><span class="line"><span class="built_in">WaitCrossCoreSync</span>(flag);</span><br><span class="line"><span class="type">uint64_t</span> start = <span class="built_in">GetSystemCycle</span>();</span><br><span class="line"></span><br><span class="line"><span class="comment">// 消费数据</span></span><br><span class="line"><span class="comment">// ...</span></span><br><span class="line"></span><br><span class="line"><span class="built_in">SetCrossCoreSync</span>(nextFlag);</span><br><span class="line"><span class="type">uint64_t</span> end = <span class="built_in">GetSystemCycle</span>();</span><br></pre></td></tr></table></figure>
<p>这样可以避免把等待上游完成的时间错误计入消费阶段本身。</p>
<p>如果希望单独分析等待时间，可以将等待过程拆成独立 probe：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br><span class="line">4</span><br><span class="line">5</span><br><span class="line">6</span><br><span class="line">7</span><br><span class="line">8</span><br><span class="line">9</span><br><span class="line">10</span><br></pre></td><td class="code"><pre><span class="line"><span class="type">uint64_t</span> waitStart = <span class="built_in">GetSystemCycle</span>();</span><br><span class="line"></span><br><span class="line"><span class="built_in">WaitCrossCoreSync</span>(flag);</span><br><span class="line"></span><br><span class="line"><span class="type">uint64_t</span> waitEnd = <span class="built_in">GetSystemCycle</span>();</span><br><span class="line"></span><br><span class="line"><span class="keyword">if</span> (<span class="built_in">GetBlockIdx</span>() == <span class="number">0</span>) &#123;</span><br><span class="line">    <span class="built_in">printf</span>(<span class="string">&quot;[STAGE_WAIT] start=%lu end=%lu dur=%lu\n&quot;</span>,</span><br><span class="line">        waitStart, waitEnd, waitEnd - waitStart);</span><br><span class="line">&#125;</span><br></pre></td></tr></table></figure>
<h3 id="5-3-外层测量与内部测量的区别">5.3 外层测量与内部测量的区别</h3>
<p>下面这种外层测量：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br><span class="line">4</span><br><span class="line">5</span><br></pre></td><td class="code"><pre><span class="line"><span class="type">uint64_t</span> start = <span class="built_in">GetSystemCycle</span>();</span><br><span class="line"></span><br><span class="line"><span class="built_in">RunStage</span>();</span><br><span class="line"></span><br><span class="line"><span class="type">uint64_t</span> end = <span class="built_in">GetSystemCycle</span>();</span><br></pre></td></tr></table></figure>
<p>只能表示 <code>RunStage()</code> 在当前调用方看来经历了多长时间。</p>
<p>如果 <code>RunStage()</code> 内部包含异步任务提交，那么函数返回时，硬件上的实际计算可能尚未完成。</p>
<p>因此，对于异步代码，应尽量把 probe 放到真正的同步边界附近，而不是只测量外层函数调用。</p>
<hr>
<h2 id="6-绝对-Cycle-对齐">6. 绝对 Cycle 对齐</h2>
<p>由于共享函数或深层函数无法直接访问Host侧的全局变量，probe 只能输出绝对 cycle。为了比较不同位置的时间关系，可以在主流程入口记录一个统一基准：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br><span class="line">4</span><br><span class="line">5</span><br></pre></td><td class="code"><pre><span class="line"><span class="type">uint64_t</span> base = <span class="built_in">GetSystemCycle</span>();</span><br><span class="line"></span><br><span class="line"><span class="keyword">if</span> (<span class="built_in">GetBlockIdx</span>() == <span class="number">0</span>) &#123;</span><br><span class="line">    <span class="built_in">printf</span>(<span class="string">&quot;[T_BASE] %lu\n&quot;</span>, base);</span><br><span class="line">&#125;</span><br></pre></td></tr></table></figure>
<p>其他 probe 输出：</p>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br></pre></td><td class="code"><pre><span class="line">[STAGE_A] start=1049000 end=1049500 dur=500</span><br><span class="line">[STAGE_B] start=1050500 end=1050800 dur=300</span><br></pre></td></tr></table></figure>
<p>相对主流程入口的 offset 可按以下方式计算：</p>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br></pre></td><td class="code"><pre><span class="line">relative_start = probe_start - T_BASE</span><br><span class="line">relative_end   = probe_end   - T_BASE</span><br></pre></td></tr></table></figure>
<p>例如：</p>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br></pre></td><td class="code"><pre><span class="line">[T_BASE] 1048576</span><br><span class="line">[STAGE_A] start=1049000 end=1049500 dur=500</span><br></pre></td></tr></table></figure>
<p>则：</p>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br></pre></td><td class="code"><pre><span class="line">STAGE_A relative start = 1049000 - 1048576 = 424 cycles</span><br></pre></td></tr></table></figure>
<p>这表示该阶段在基准点之后 424 cycles 开始。</p>
<p>如果要绘制完整时间线，可以将每个 probe 转换为：</p>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br></pre></td><td class="code"><pre><span class="line">[relative_start, relative_end]</span><br></pre></td></tr></table></figure>
<p>例如：</p>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br></pre></td><td class="code"><pre><span class="line">STAGE_A: [424, 924]</span><br></pre></td></tr></table></figure>
<p>需要注意，不同核、不同子核或不同硬件计时域读取到的绝对 cycle，不一定天然可以直接比较。进行跨核时间线分析前，应先确认这些执行单元的 cycle 计数器是否具有共同基准。</p>
<hr>
<h2 id="7-Probe-设计建议">7. Probe 设计建议</h2>
<p>可以按以下层次布置 probe：</p>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br><span class="line">4</span><br><span class="line">5</span><br><span class="line">6</span><br><span class="line">7</span><br><span class="line">8</span><br><span class="line">9</span><br><span class="line">10</span><br><span class="line">11</span><br><span class="line">12</span><br><span class="line">13</span><br><span class="line">14</span><br><span class="line">15</span><br><span class="line">16</span><br></pre></td><td class="code"><pre><span class="line">主流程入口</span><br><span class="line">  │ [T_BASE]</span><br><span class="line">  │</span><br><span class="line">  ├─ 阶段 A</span><br><span class="line">  │   ├─ [STAGE_A]</span><br><span class="line">  │   ├─ [STAGE_A_WAIT]</span><br><span class="line">  │   └─ [STAGE_A_COMPUTE]</span><br><span class="line">  │</span><br><span class="line">  ├─ 阶段 B</span><br><span class="line">  │   ├─ [STAGE_B]</span><br><span class="line">  │   ├─ [STAGE_B_LOAD]</span><br><span class="line">  │   └─ [STAGE_B_WRITEBACK]</span><br><span class="line">  │</span><br><span class="line">  └─ 阶段 C</span><br><span class="line">      ├─ [STAGE_C]</span><br><span class="line">      └─ [STAGE_C_SYNC]</span><br></pre></td></tr></table></figure>
<p>建议先添加粗粒度 probe，确定主要瓶颈所在阶段，再在耗时较大的阶段内部增加细粒度 probe。</p>
<p>常见 probe 类型包括：</p>
<table>
<thead>
<tr>
<th>Probe 类型</th>
<th>测量内容</th>
</tr>
</thead>
<tbody>
<tr>
<td>阶段总耗时</td>
<td>某个执行阶段从真实入口到真实完成边界的时间</td>
</tr>
<tr>
<td>等待耗时</td>
<td>等待跨核同步、流水事件或资源就绪的时间</td>
</tr>
<tr>
<td>计算耗时</td>
<td>不包含等待的核心计算时间</td>
</tr>
<tr>
<td>数据搬运耗时</td>
<td>GM、UB、L1、L0 等存储层级之间的数据移动时间</td>
</tr>
<tr>
<td>写回耗时</td>
<td>结果转换、搬运并写回 GM 的时间</td>
</tr>
<tr>
<td>Pipeline gap</td>
<td>上一阶段结束到下一阶段开始之间的间隔</td>
</tr>
</tbody>
</table>
<p>推荐按照以下顺序逐步细化：</p>
<ol>
<li>先测量完整阶段；</li>
<li>判断哪个阶段耗时最大；</li>
<li>将该阶段拆分为等待、计算和搬运；</li>
<li>判断耗时主要来自同步等待还是实际计算；</li>
<li>继续细化最耗时的子阶段。</li>
</ol>
<p>不要一开始就在大量位置同时插入 probe，否则 <code>PipeBarrier</code> 和 <code>printf</code> 本身会明显改变执行过程。</p>
<hr>
<h2 id="8-Warmup-与输出抑制">8. Warmup 与输出抑制</h2>
<h3 id="8-1-为什么至少需要一次-Warmup">8.1 为什么至少需要一次 Warmup</h3>
<p>进行周期测量时，正式计时前建议至少执行一次 warmup，不要直接将第一次算子执行结果作为稳定性能数据。</p>
<p>第一次执行可能受到以下一次性或冷启动因素影响：</p>
<ul>
<li>运行时、执行器或算子相关资源尚未完全初始化；</li>
<li>工作空间、页表或相关设备资源首次访问；</li>
<li>代码、指令或数据缓存处于冷状态；</li>
<li>流水线和跨核同步尚未进入相对稳定状态；</li>
<li>首次执行可能包含后续迭代不会重复出现的额外开销。</li>
</ul>
<p>因此，当 <code>warmup=0</code> 时，probe 测得的 cycle 往往波动更明显，单次结果的误差也可能偏大。</p>
<p>除非正在专门分析冷启动行为，否则建议：</p>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br></pre></td><td class="code"><pre><span class="line">warmup &gt;= 1</span><br></pre></td></tr></table></figure>
<p>调试 kernel 内部 probe 时，为减少日志量，可以使用：</p>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br></pre></td><td class="code"><pre><span class="line">warmup = 1</span><br><span class="line">repeat = 1</span><br></pre></td></tr></table></figure>
<p>例如，在 BSA benchmark 中可以这样运行：</p>
<figure class="highlight bash"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br><span class="line">4</span><br><span class="line">5</span><br><span class="line">6</span><br><span class="line">7</span><br><span class="line">8</span><br><span class="line">9</span><br><span class="line">10</span><br><span class="line">11</span><br><span class="line">12</span><br><span class="line">13</span><br><span class="line">14</span><br></pre></td><td class="code"><pre><span class="line">./benchmark_bsa \</span><br><span class="line">  --batch 1 \</span><br><span class="line">  --q-seq 256 \</span><br><span class="line">  --kv-seq 256 \</span><br><span class="line">  --heads 1 \</span><br><span class="line">  --kv-heads 1 \</span><br><span class="line">  --head-dim 128 \</span><br><span class="line">  --block-x 128 \</span><br><span class="line">  --block-y 128 \</span><br><span class="line">  --density 1.0 \</span><br><span class="line">  --warmup 1 \</span><br><span class="line">  --repeat 1 \</span><br><span class="line">  --inner-precise 4 \</span><br><span class="line">  --device 4</span><br></pre></td></tr></table></figure>
<p>需要获得更稳定的整体性能统计时，可以增加 warmup 和 repeat，例如：</p>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br></pre></td><td class="code"><pre><span class="line">warmup &gt;= 3</span><br><span class="line">repeat &gt;= 10</span><br></pre></td></tr></table></figure>
<p>Warmup 仅用于让算子运行状态趋于稳定，不应计入最终耗时统计。</p>
<h3 id="8-2-为什么需要抑制-Warmup-输出">8.2 为什么需要抑制 Warmup 输出</h3>
<p>如果 kernel 中加入了 <code>printf</code> probe，那么 warmup 阶段和正式测量阶段都会产生相同格式的日志。</p>
<p>例如：</p>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br></pre></td><td class="code"><pre><span class="line">[STAGE_A] start=... end=... dur=...</span><br><span class="line">[STAGE_A] start=... end=... dur=...</span><br></pre></td></tr></table></figure>
<p>这些输出无法直接判断哪一条来自 warmup，哪一条来自正式测量，也可能干扰后续日志解析。</p>
<p>因此，可以在 warmup 阶段临时将进程标准输出 <code>stdout</code> 重定向到 <code>/dev/null</code>：</p>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br><span class="line">4</span><br><span class="line">5</span><br><span class="line">6</span><br><span class="line">7</span><br><span class="line">8</span><br><span class="line">9</span><br><span class="line">10</span><br><span class="line">11</span><br><span class="line">12</span><br><span class="line">13</span><br></pre></td><td class="code"><pre><span class="line">保存当前 stdout</span><br><span class="line">    ↓</span><br><span class="line">将 stdout 重定向到 /dev/null</span><br><span class="line">    ↓</span><br><span class="line">执行所有 warmup</span><br><span class="line">    ↓</span><br><span class="line">同步 stream，等待 warmup kernel 执行完成</span><br><span class="line">    ↓</span><br><span class="line">等待异步 kernel printf 刷出</span><br><span class="line">    ↓</span><br><span class="line">恢复原来的 stdout</span><br><span class="line">    ↓</span><br><span class="line">开始正式计时</span><br></pre></td></tr></table></figure>
<p>在 <code>stdout</code> 指向 <code>/dev/null</code> 期间，写入标准输出的内容会被丢弃。</p>
<h3 id="8-3-BSA-Benchmark-中的实现">8.3 BSA Benchmark 中的实现</h3>
<p>BSA benchmark 使用以下代码抑制 warmup 阶段的输出：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br><span class="line">4</span><br><span class="line">5</span><br><span class="line">6</span><br><span class="line">7</span><br><span class="line">8</span><br><span class="line">9</span><br><span class="line">10</span><br><span class="line">11</span><br><span class="line">12</span><br><span class="line">13</span><br><span class="line">14</span><br><span class="line">15</span><br><span class="line">16</span><br><span class="line">17</span><br><span class="line">18</span><br><span class="line">19</span><br><span class="line">20</span><br><span class="line">21</span><br><span class="line">22</span><br><span class="line">23</span><br><span class="line">24</span><br><span class="line">25</span><br><span class="line">26</span><br><span class="line">27</span><br><span class="line">28</span><br><span class="line">29</span><br><span class="line">30</span><br><span class="line">31</span><br><span class="line">32</span><br><span class="line">33</span><br><span class="line">34</span><br><span class="line">35</span><br><span class="line">36</span><br><span class="line">37</span><br><span class="line">38</span><br><span class="line">39</span><br><span class="line">40</span><br><span class="line">41</span><br><span class="line">42</span><br><span class="line">43</span><br></pre></td><td class="code"><pre><span class="line"><span class="comment">// 先刷新 stdout，避免重定向前的日志被误吞。</span></span><br><span class="line"><span class="built_in">fflush</span>(stdout);</span><br><span class="line"></span><br><span class="line"><span class="comment">// 备份当前标准输出文件描述符。</span></span><br><span class="line"><span class="comment">// stdout 可能指向终端，也可能指向用户重定向的日志文件。</span></span><br><span class="line"><span class="type">int</span> stdoutBak = <span class="built_in">dup</span>(STDOUT_FILENO);</span><br><span class="line"></span><br><span class="line"><span class="comment">// 打开 /dev/null。</span></span><br><span class="line"><span class="type">int</span> devNull = <span class="built_in">open</span>(<span class="string">&quot;/dev/null&quot;</span>, O_WRONLY);</span><br><span class="line"></span><br><span class="line"><span class="comment">// 将 STDOUT_FILENO 重定向到 /dev/null。</span></span><br><span class="line"><span class="built_in">dup2</span>(devNull, STDOUT_FILENO);</span><br><span class="line"></span><br><span class="line"><span class="comment">// dup2 完成后，STDOUT_FILENO 已持有对应引用，</span></span><br><span class="line"><span class="comment">// 原始 devNull 文件描述符可以关闭。</span></span><br><span class="line"><span class="built_in">close</span>(devNull);</span><br><span class="line"></span><br><span class="line"><span class="comment">// Warmup 阶段。</span></span><br><span class="line"><span class="comment">// 此时 stdout 指向 /dev/null，相关输出不会显示。</span></span><br><span class="line"><span class="keyword">for</span> (<span class="type">int32_t</span> i = <span class="number">0</span>; i &lt; args.warmup; ++i) &#123;</span><br><span class="line">    <span class="type">int</span> launchRet = <span class="built_in">launchOnce</span>();</span><br><span class="line">    <span class="keyword">if</span> (launchRet != ACL_SUCCESS) &#123;</span><br><span class="line">        <span class="keyword">return</span> launchRet;</span><br><span class="line">    &#125;</span><br><span class="line">&#125;</span><br><span class="line"></span><br><span class="line"><span class="comment">// 算子调用通常是异步提交的。</span></span><br><span class="line"><span class="comment">// 必须等待 warmup kernel 真正执行完成后才能恢复 stdout。</span></span><br><span class="line"><span class="built_in">CHECK_ACL</span>(<span class="built_in">aclrtSynchronizeStream</span>(stream));</span><br><span class="line"></span><br><span class="line"><span class="comment">// kernel printf 或设备日志可能通过异步日志通路送达。</span></span><br><span class="line"><span class="comment">// 即使 stream 已同步完成，日志仍可能稍晚才刷新到主机。</span></span><br><span class="line"><span class="comment">// 因此在 stdout 仍指向 /dev/null 时额外等待一段时间。</span></span><br><span class="line"><span class="built_in">usleep</span>(<span class="number">500000</span>);</span><br><span class="line"></span><br><span class="line"><span class="comment">// 清理静默阶段可能残留的 stdout 用户态缓冲。</span></span><br><span class="line"><span class="built_in">fflush</span>(stdout);</span><br><span class="line"></span><br><span class="line"><span class="comment">// 恢复原来的标准输出。</span></span><br><span class="line"><span class="built_in">dup2</span>(stdoutBak, STDOUT_FILENO);</span><br><span class="line"></span><br><span class="line"><span class="comment">// 关闭备份文件描述符。</span></span><br><span class="line"><span class="built_in">close</span>(stdoutBak);</span><br></pre></td></tr></table></figure>
<p>恢复 stdout 后，再开始正式计时：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br><span class="line">4</span><br><span class="line">5</span><br><span class="line">6</span><br><span class="line">7</span><br><span class="line">8</span><br><span class="line">9</span><br><span class="line">10</span><br><span class="line">11</span><br><span class="line">12</span><br><span class="line">13</span><br><span class="line">14</span><br><span class="line">15</span><br><span class="line">16</span><br><span class="line">17</span><br><span class="line">18</span><br><span class="line">19</span><br><span class="line">20</span><br><span class="line">21</span><br><span class="line">22</span><br><span class="line">23</span><br><span class="line">24</span><br><span class="line">25</span><br><span class="line">26</span><br><span class="line">27</span><br><span class="line">28</span><br></pre></td><td class="code"><pre><span class="line">aclrtEvent startEvent = <span class="literal">nullptr</span>;</span><br><span class="line">aclrtEvent endEvent = <span class="literal">nullptr</span>;</span><br><span class="line"></span><br><span class="line"><span class="built_in">CHECK_ACL</span>(<span class="built_in">aclrtCreateEvent</span>(&amp;startEvent));</span><br><span class="line"><span class="built_in">CHECK_ACL</span>(<span class="built_in">aclrtCreateEvent</span>(&amp;endEvent));</span><br><span class="line"></span><br><span class="line"><span class="built_in">CHECK_ACL</span>(<span class="built_in">aclrtRecordEvent</span>(startEvent, stream));</span><br><span class="line"></span><br><span class="line"><span class="keyword">for</span> (<span class="type">int32_t</span> i = <span class="number">0</span>; i &lt; args.repeat; ++i) &#123;</span><br><span class="line">    <span class="type">int</span> launchRet = <span class="built_in">launchOnce</span>();</span><br><span class="line">    <span class="keyword">if</span> (launchRet != ACL_SUCCESS) &#123;</span><br><span class="line">        <span class="keyword">return</span> launchRet;</span><br><span class="line">    &#125;</span><br><span class="line">&#125;</span><br><span class="line"></span><br><span class="line"><span class="built_in">CHECK_ACL</span>(<span class="built_in">aclrtRecordEvent</span>(endEvent, stream));</span><br><span class="line"><span class="built_in">CHECK_ACL</span>(<span class="built_in">aclrtSynchronizeStream</span>(stream));</span><br><span class="line"></span><br><span class="line"><span class="type">float</span> elapsedMs = <span class="number">0.0f</span>;</span><br><span class="line"></span><br><span class="line"><span class="built_in">CHECK_ACL</span>(</span><br><span class="line">    <span class="built_in">aclrtEventElapsedTime</span>(</span><br><span class="line">        &amp;elapsedMs,</span><br><span class="line">        startEvent,</span><br><span class="line">        endEvent));</span><br><span class="line"></span><br><span class="line"><span class="type">double</span> averageUs =</span><br><span class="line">    <span class="built_in">static_cast</span>&lt;<span class="type">double</span>&gt;(elapsedMs) * <span class="number">1000.0</span> / args.repeat;</span><br></pre></td></tr></table></figure>
<p>完整执行顺序为：</p>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br><span class="line">4</span><br><span class="line">5</span><br><span class="line">6</span><br><span class="line">7</span><br><span class="line">8</span><br><span class="line">9</span><br><span class="line">10</span><br><span class="line">11</span><br><span class="line">12</span><br><span class="line">13</span><br><span class="line">14</span><br><span class="line">15</span><br><span class="line">16</span><br><span class="line">17</span><br></pre></td><td class="code"><pre><span class="line">重定向 stdout</span><br><span class="line">    ↓</span><br><span class="line">执行 warmup</span><br><span class="line">    ↓</span><br><span class="line">aclrtSynchronizeStream</span><br><span class="line">    ↓</span><br><span class="line">等待 kernel printf 异步刷新</span><br><span class="line">    ↓</span><br><span class="line">恢复 stdout</span><br><span class="line">    ↓</span><br><span class="line">记录 startEvent</span><br><span class="line">    ↓</span><br><span class="line">执行正式 repeat</span><br><span class="line">    ↓</span><br><span class="line">记录 endEvent</span><br><span class="line">    ↓</span><br><span class="line">同步并计算正式耗时</span><br></pre></td></tr></table></figure>
<h3 id="8-4-需要包含的头文件">8.4 需要包含的头文件</h3>
<p>上述代码使用了 <code>dup</code>、<code>dup2</code>、<code>close</code>、<code>usleep</code>、<code>open</code> 和 <code>O_WRONLY</code>，需要包含：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br></pre></td><td class="code"><pre><span class="line"><span class="meta">#<span class="keyword">include</span> <span class="string">&lt;cstdio&gt;</span></span></span><br><span class="line"><span class="meta">#<span class="keyword">include</span> <span class="string">&lt;fcntl.h&gt;</span></span></span><br><span class="line"><span class="meta">#<span class="keyword">include</span> <span class="string">&lt;unistd.h&gt;</span></span></span><br></pre></td></tr></table></figure>
<p>其中：</p>
<ul>
<li><code>&lt;cstdio&gt;</code> 提供 <code>fflush</code> 和 <code>stdout</code>；</li>
<li><code>&lt;fcntl.h&gt;</code> 提供 <code>open</code> 和 <code>O_WRONLY</code>；</li>
<li><code>&lt;unistd.h&gt;</code> 提供 <code>dup</code>、<code>dup2</code>、<code>close</code> 和 <code>usleep</code>。</li>
</ul>
<hr>
<h2 id="9-Warmup-输出抑制的常见陷阱">9. Warmup 输出抑制的常见陷阱</h2>
<h3 id="9-1-完全不进行-Warmup">9.1 完全不进行 Warmup</h3>
<figure class="highlight bash"><table><tr><td class="gutter"><pre><span class="line">1</span><br></pre></td><td class="code"><pre><span class="line">./benchmark_bsa ... --warmup 0</span><br></pre></td></tr></table></figure>
<p>这种情况下，第一次执行中的初始化、冷缓存和首次资源访问开销都会进入测量结果。</p>
<p>这通常会导致 cycle 波动更加明显，测量误差偏大。</p>
<p>除非专门测试冷启动，否则建议至少使用：</p>
<figure class="highlight bash"><table><tr><td class="gutter"><pre><span class="line">1</span><br></pre></td><td class="code"><pre><span class="line">--warmup 1</span><br></pre></td></tr></table></figure>
<h3 id="9-2-Warmup-循环结束后不进行-Stream-同步">9.2 Warmup 循环结束后不进行 Stream 同步</h3>
<p>下面的写法存在问题：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br><span class="line">4</span><br><span class="line">5</span><br><span class="line">6</span><br></pre></td><td class="code"><pre><span class="line"><span class="keyword">for</span> (<span class="type">int32_t</span> i = <span class="number">0</span>; i &lt; args.warmup; ++i) &#123;</span><br><span class="line">    <span class="built_in">launchOnce</span>();</span><br><span class="line">&#125;</span><br><span class="line"></span><br><span class="line"><span class="comment">// 错误：设备上的 warmup kernel 可能还没有执行完成。</span></span><br><span class="line"><span class="built_in">dup2</span>(stdoutBak, STDOUT_FILENO);</span><br></pre></td></tr></table></figure>
<p>因为 <code>launchOnce()</code> 可能只完成了异步提交。</p>
<p>恢复 stdout 前必须调用：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br></pre></td><td class="code"><pre><span class="line"><span class="built_in">aclrtSynchronizeStream</span>(stream);</span><br></pre></td></tr></table></figure>
<h3 id="9-3-Stream-同步完成后立即恢复-Stdout">9.3 Stream 同步完成后立即恢复 Stdout</h3>
<p>某些 kernel 日志并不会随着 stream 同步立即出现在主机端。</p>
<p>如果同步后立刻恢复 stdout，仍可能出现少量迟到的 warmup 输出：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br><span class="line">4</span><br></pre></td><td class="code"><pre><span class="line"><span class="built_in">aclrtSynchronizeStream</span>(stream);</span><br><span class="line"></span><br><span class="line"><span class="comment">// 可能恢复得过早。</span></span><br><span class="line"><span class="built_in">dup2</span>(stdoutBak, STDOUT_FILENO);</span><br></pre></td></tr></table></figure>
<p>可以在 stdout 仍被抑制时增加一个较短的日志刷新窗口：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br></pre></td><td class="code"><pre><span class="line"><span class="built_in">aclrtSynchronizeStream</span>(stream);</span><br><span class="line"><span class="built_in">usleep</span>(<span class="number">500000</span>);</span><br><span class="line"><span class="built_in">dup2</span>(stdoutBak, STDOUT_FILENO);</span><br></pre></td></tr></table></figure>
<h3 id="9-4-重定向前没有调用-fflush">9.4 重定向前没有调用 <code>fflush</code></h3>
<p>stdout 在连接终端时通常采用行缓冲，在重定向到文件时可能采用全缓冲。</p>
<p>如果重定向前不调用：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br></pre></td><td class="code"><pre><span class="line"><span class="built_in">fflush</span>(stdout);</span><br></pre></td></tr></table></figure>
<p>此前尚未刷新到文件描述符的数据，也可能被写入 <code>/dev/null</code>。</p>
<h3 id="9-5-异常返回时没有恢复-Stdout">9.5 异常返回时没有恢复 Stdout</h3>
<p>以下写法存在问题：</p>
<figure class="highlight cpp"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br><span class="line">4</span><br><span class="line">5</span><br><span class="line">6</span><br><span class="line">7</span><br></pre></td><td class="code"><pre><span class="line"><span class="keyword">for</span> (<span class="type">int32_t</span> i = <span class="number">0</span>; i &lt; args.warmup; ++i) &#123;</span><br><span class="line">    <span class="type">int</span> launchRet = <span class="built_in">launchOnce</span>();</span><br><span class="line"></span><br><span class="line">    <span class="keyword">if</span> (launchRet != ACL_SUCCESS) &#123;</span><br><span class="line">        <span class="keyword">return</span> launchRet;</span><br><span class="line">    &#125;</span><br><span class="line">&#125;</span><br></pre></td></tr></table></figure>
<p>如果 warmup 执行失败并直接 <code>return</code>，stdout 此时仍指向 <code>/dev/null</code>。</p>
<p>后续错误信息和清理日志也可能全部丢失。</p>
<p>更稳妥的方法是：</p>
<ul>
<li>在异常返回前显式恢复 stdout；</li>
<li>或使用 RAII 类，在作用域退出时自动恢复 stdout。</li>
</ul>
<h3 id="9-6-只运行一次就下结论">9.6 只运行一次就下结论</h3>
<p>即使已经进行了 warmup，单次执行仍可能受到系统负载、设备调度或其他运行时因素影响。</p>
<p>对于重要结论，建议进行多次测量，并观察：</p>
<ul>
<li>最小值；</li>
<li>中位数；</li>
<li>平均值；</li>
<li>最大值；</li>
<li>标准差或波动范围。</li>
</ul>
<hr>
<h2 id="10-编译与运行建议">10. 编译与运行建议</h2>
<p>添加 probe 后，需要重新编译并运行程序。</p>
<p>具体编译命令和运行参数由用户当前工程决定。</p>
<p>建议调试时：</p>
<ul>
<li>至少执行一次 warmup；</li>
<li>调试单个 probe 时减少 repeat 次数；</li>
<li>使用较小且稳定的输入；</li>
<li>固定设备、输入 shape 和运行参数；</li>
<li>避免同时运行其他高负载任务；</li>
<li>确认 warmup 不在正式计时区间内；</li>
<li>多次运行并比较结果，排除偶然波动。</li>
</ul>
<p>仅调试 kernel 内部 probe、希望减少日志量时，可以使用：</p>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br></pre></td><td class="code"><pre><span class="line">warmup = 1</span><br><span class="line">repeat = 1</span><br></pre></td></tr></table></figure>
<p>需要获得较稳定的性能统计时，可以使用：</p>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br></pre></td><td class="code"><pre><span class="line">warmup &gt;= 3</span><br><span class="line">repeat &gt;= 10</span><br></pre></td></tr></table></figure>
<p>如果需要测量 kernel 内部不同迭代的周期，应谨慎设置 <code>repeat</code>。</p>
<p><code>repeat</code> 大于 1 时，每次 kernel 执行都会输出 probe 日志，容易产生大量重复内容。此时可以：</p>
<ul>
<li>将 <code>repeat</code> 设置为 1；</li>
<li>或在日志中加入执行轮次；</li>
<li>或只对某一轮执行启用 probe。</li>
</ul>
<hr>
<h2 id="11-数据解读">11. 数据解读</h2>
<p>输出示例：</p>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br><span class="line">3</span><br><span class="line">4</span><br><span class="line">5</span><br></pre></td><td class="code"><pre><span class="line">[T_BASE] 1048576</span><br><span class="line">[STAGE_A] start=1049000 end=1049500 dur=500</span><br><span class="line">[STAGE_B_WAIT] start=1049510 end=1050500 dur=990</span><br><span class="line">[STAGE_B_COMPUTE] start=1050500 end=1050800 dur=300</span><br><span class="line">[STAGE_C] start=1051000 end=1051600 dur=600</span><br></pre></td></tr></table></figure>
<p>可以重点分析以下指标：</p>
<table>
<thead>
<tr>
<th>指标</th>
<th>计算方式</th>
<th>含义</th>
</tr>
</thead>
<tbody>
<tr>
<td>阶段耗时</td>
<td>对应 probe 的 <code>dur</code></td>
<td>某阶段的完整实际执行时间</td>
</tr>
<tr>
<td>等待占比</td>
<td><code>WAIT dur / 阶段总 dur</code></td>
<td>判断瓶颈是否来自同步等待</td>
</tr>
<tr>
<td>计算占比</td>
<td><code>COMPUTE dur / 阶段总 dur</code></td>
<td>判断核心计算是否为主要瓶颈</td>
</tr>
<tr>
<td>搬运占比</td>
<td><code>LOAD</code> 或 <code>WRITEBACK</code> 的 <code>dur</code></td>
<td>判断数据移动是否拖慢执行</td>
</tr>
<tr>
<td>Pipeline gap</td>
<td>下一阶段 <code>start</code> 减上一阶段 <code>end</code></td>
<td>判断阶段之间是否存在空闲或通信延迟</td>
</tr>
<tr>
<td>相对启动时间</td>
<td><code>probe start - T_BASE</code></td>
<td>判断各阶段在完整执行流程中的位置</td>
</tr>
</tbody>
</table>
<h3 id="11-1-阶段耗时">11.1 阶段耗时</h3>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br></pre></td><td class="code"><pre><span class="line">stage_duration = stage_end - stage_start</span><br></pre></td></tr></table></figure>
<p>通常直接对应日志中的 <code>dur</code>。</p>
<h3 id="11-2-等待占比">11.2 等待占比</h3>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br></pre></td><td class="code"><pre><span class="line">wait_ratio = wait_duration / total_stage_duration</span><br></pre></td></tr></table></figure>
<p>如果等待占比较高，说明该执行单元的大量时间用于等待：</p>
<ul>
<li>上游数据；</li>
<li>跨核同步；</li>
<li>流水事件；</li>
<li>数据搬运完成；</li>
<li>共享资源释放。</li>
</ul>
<h3 id="11-3-计算占比">11.3 计算占比</h3>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br></pre></td><td class="code"><pre><span class="line">compute_ratio = compute_duration / total_stage_duration</span><br></pre></td></tr></table></figure>
<p>如果计算占比较高，说明瓶颈主要位于实际计算过程。</p>
<p>如果阶段总耗时很大，但计算占比较低，则更可能是同步或访存问题。</p>
<h3 id="11-4-Pipeline-Gap">11.4 Pipeline Gap</h3>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br></pre></td><td class="code"><pre><span class="line">pipeline_gap =</span><br><span class="line">    next_stage_start - previous_stage_end</span><br></pre></td></tr></table></figure>
<p>例如：</p>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br><span class="line">2</span><br></pre></td><td class="code"><pre><span class="line">[STAGE_A] end=1049500</span><br><span class="line">[STAGE_B] start=1050500</span><br></pre></td></tr></table></figure>
<p>则：</p>
<figure class="highlight text"><table><tr><td class="gutter"><pre><span class="line">1</span><br></pre></td><td class="code"><pre><span class="line">pipeline_gap = 1050500 - 1049500 = 1000 cycles</span><br></pre></td></tr></table></figure>
<p>这个间隔可能来自：</p>
<ul>
<li>跨核同步传播；</li>
<li>下游调度延迟；</li>
<li>数据尚未可见；</li>
<li>资源冲突；</li>
<li>输出日志本身造成的扰动；</li>
<li>两个 probe 不在完全相同的计时域。</li>
</ul>
<p>因此，Pipeline gap 应结合代码中的同步关系共同分析。</p>
<h3 id="11-5-结果波动">11.5 结果波动</h3>
<p>如果某个 probe 的持续时间波动明显，应增加运行次数，观察最小值、中位数和最大值，而不是只依据单次结果判断。</p>
<p>对于性能优化，最小值通常可以反映系统干扰较小时的执行能力，中位数更适合表示常见运行水平。</p>
<hr>
<h2 id="12-注意事项">12. 注意事项</h2>
<ul>
<li><code>PipeBarrier&lt;PIPE_ALL&gt;()</code> 会改变原始执行时序，因此 probe 本身可能产生额外开销；</li>
<li>一次运行只启用一个 probe，不要同时采集多个 probe；</li>
<li><code>printf</code> 的单次开销很大，虽然通常相对稳定，但多个 <code>printf</code> 会累积并延迟后续代码执行，使后续 probe 的时间戳和 Pipeline gap 混入打印开销；</li>
<li><code>printf</code> 也会引入额外开销，应尽量减少输出次数；</li>
<li>正式测量前建议至少执行一次 warmup；</li>
<li>warmup 不应计入正式计时区间；</li>
<li>应抑制或明确标记 warmup 阶段的输出；</li>
<li>对异步代码，应以真实同步点作为测量边界；</li>
<li>外层函数返回不一定代表设备侧异步任务完成；</li>
<li>不同核或不同流水线读取到的绝对 cycle，应先确认是否可以直接比较；</li>
<li>循环内部的 probe 应输出迭代编号，便于区分不同轮次；</li>
<li>完成调试后，应关闭或移除 probe，避免影响正式运行性能。</li>
</ul>

    </div>

    
    
    

    <footer class="post-footer">
          <div class="post-tags">
              <a href="/tags/AI-Infra/" rel="tag"># AI Infra</a>
              <a href="/tags/Ascend-C/" rel="tag"># Ascend C</a>
              <a href="/tags/%E7%AE%97%E5%AD%90%E5%BC%80%E5%8F%91/" rel="tag"># 算子开发</a>
              <a href="/tags/%E4%BD%BF%E7%94%A8%E6%96%87%E6%A1%A3/" rel="tag"># 使用文档</a>
              <a href="/tags/%E5%90%ABAI%E7%94%9F%E6%88%90/" rel="tag"># 含AI生成</a>
          </div>

        

          <div class="post-nav">
            <div class="post-nav-item">
                <a href="/2026/07/16/ascendc/debug-dumptensor/" rel="prev" title="Ascend C DumpTensor精度调试工作流">
                  <i class="fa fa-angle-left"></i> Ascend C DumpTensor精度调试工作流
                </a>
            </div>
            <div class="post-nav-item">
                <a href="/2026/07/18/paper-notes/trustworthy-ai/raglens/" rel="next" title="[论文笔记] Toward Faithful Retrieval-Augmented Generation with Sparse Autoencoders (2026.02, ICLR 2026)">
                  [论文笔记] Toward Faithful Retrieval-Augmented Generation with Sparse Autoencoders (2026.02, ICLR 2026) <i class="fa fa-angle-right"></i>
                </a>
            </div>
          </div>
    </footer>
  </article>
</div>






    <div class="comments"><div id="twikoo-comments"></div></div>
</div>
  </main>

  <footer class="footer">
    <div class="footer-inner">

  <div class="copyright">
    &copy; 
    <span itemprop="copyrightYear">2026</span>
    <span class="with-love">
      <i class="fa fa-heart"></i>
    </span>
    <span class="author" itemprop="copyrightHolder">glerium</span>
  </div>
<div class="wordcount">
  <span class="post-meta-item">
    <span class="post-meta-item-icon">
      <i class="fa fa-chart-line"></i>
    </span>
    <span title="站点总字数">175k</span>
  </span>
  <span class="post-meta-item">
    <span class="post-meta-item-icon">
      <i class="fa fa-coffee"></i>
    </span>
    <span title="站点阅读时长">2:39</span>
  </span>
</div>
  <div class="powered-by">由 <a href="https://hexo.io/" rel="noopener" target="_blank">Hexo</a> & <a href="https://theme-next.js.org/pisces/" rel="noopener" target="_blank">NexT.Pisces</a> 强力驱动
  </div>

    </div>
  </footer>

  
  <div class="toggle sidebar-toggle" role="button">
    <span class="toggle-line"></span>
    <span class="toggle-line"></span>
    <span class="toggle-line"></span>
  </div>
  <div class="sidebar-dimmer"></div>
  <div class="back-to-top" role="button" aria-label="返回顶部">
    <i class="fa fa-arrow-up fa-lg"></i>
    <span>0%</span>
  </div>

<noscript>
  <div class="noscript-warning">Theme NexT works best with JavaScript enabled</div>
</noscript>
<script class="next-config" data-name="twikoo" type="application/json">{"enable":true,"visitor":true,"envId":"https://earnest-strudel-zks4p9.netlify.app/.netlify/functions/twikoo","el":"#twikoo-comments"}</script>
<script>
document.addEventListener('page:loaded', () => {
  NexT.utils.loadComments(CONFIG.twikoo.el)
    .then(() => NexT.utils.getScript(
      CONFIG.twikoo.jsUrl || 'https://cdn.jsdelivr.net/npm/twikoo/dist/twikoo.all.min.js',
      { condition: window.twikoo }
    ))
    .then(() => {
      twikoo.init(CONFIG.twikoo);
    });
});
</script>
<style>
.post-block, .comments {
  overflow: visible;
}
.tk-owo-emotion {
  display: inline-block;
}
</style>

</body>
</html>


---
layout: default
---

## Posts

<ul>
  {% for post in site.posts %}
    <li>
      <span style="color: #828282; font-size: 0.9em;">{{ post.date | date: "%b %-d, %Y" }}</span> —
      <a href="{{ post.url | relative_url }}">{{ post.title }}</a>
    </li>
  {% endfor %}
</ul>
